"""Снимки настроек обучения. Клиент передаёт запрос, payload строится на сервере."""

from automl_core.training_request import TrainingRequest
from automl_core.worker_payload import WorkerPayload, build_worker_payload
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from .chats import get_chat
from .datasets import get_facts, get_split
from .errors import Conflict, NotFound
from .models import Configuration


def _build(
    db: Session, user_id: int, split_id: int, request: TrainingRequest
) -> WorkerPayload:
    split = get_split(db, user_id, split_id)
    facts = get_facts(db, user_id, split.dataset_id, split_id)
    if facts.has_tuning_data and request.holdout_frac is not None:
        raise Conflict("Уже выделена validation. Уберите holdout_frac.")
    payload = build_worker_payload(facts, request)
    if (
        payload.train_fingerprint != split.train_fingerprint
        or request.target != split.target
        or request.task_type != split.problem_type
    ):
        raise Conflict("Данные подготовки изменились")
    return payload


def save_draft(
    db: Session,
    user_id: int,
    chat_id: int,
    request: TrainingRequest,
    *,
    goal: str | None = None,
) -> int:
    """Сохраняет следующую проверенную версию под блокировкой своего диалога."""
    chat = get_chat(db, user_id, chat_id, lock=True)
    if chat.split_id is None:
        raise Conflict("Сначала выберите подготовленное разбиение")
    payload = _build(db, user_id, chat.split_id, request)
    last = db.scalar(
        select(func.max(Configuration.version_no)).where(
            Configuration.chat_session_id == chat.id
        )
    )
    db.execute(
        update(Configuration)
        .where(
            Configuration.chat_session_id == chat.id, Configuration.status == "draft"
        )
        .values(status="rejected")
    )
    item = Configuration(
        user_id=user_id,
        chat_session_id=chat.id,
        split_id=chat.split_id,
        version_no=(last or 0) + 1,
        goal=goal,
        request_data=request.model_dump(mode="json"),
        worker_payload=payload.model_dump(mode="json"),
    )
    db.add(item)
    db.flush()
    return item.id


def get_configuration(
    db: Session, user_id: int, configuration_id: int, *, lock: bool = False
) -> Configuration:
    """Ищет одну версию текущего владельца."""
    stmt = select(Configuration).where(
        Configuration.id == configuration_id, Configuration.user_id == user_id
    )
    if lock:
        stmt = stmt.with_for_update().execution_options(populate_existing=True)
    row = db.scalar(stmt)
    if row is None:
        raise NotFound("Конфигурация не найдена")
    return row


def confirm_configuration(db: Session, user_id: int, configuration_id: int) -> None:
    """Сверяет снимок настроек и подтверждает только текущий черновик."""
    config = get_configuration(db, user_id, configuration_id, lock=True)
    if config.status != "draft":
        raise Conflict("Требуется активный черновик")
    payload = _build(
        db,
        user_id,
        config.split_id,
        TrainingRequest.model_validate(config.request_data),
    )
    if payload != WorkerPayload.model_validate(config.worker_payload):
        raise Conflict("Изменились правила сборки, создайте новую версию")
    config.status = "confirmed"
    config.confirmed_at = db.scalars(select(func.clock_timestamp())).one()
    db.flush()


def reject_configuration(db: Session, user_id: int, configuration_id: int) -> None:
    """Закрывает неподтверждённую версию."""
    row = get_configuration(db, user_id, configuration_id, lock=True)
    if row.status != "draft":
        raise Conflict("Требуется активный черновик")
    row.status = "rejected"
    db.flush()
