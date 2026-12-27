"""Запуски, публикация моделей и метрик. Транзакцией управляет вызывающая сторона."""

from automl_core.worker_payload import WorkerPayload
from sqlalchemy import String, cast, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from .configurations import get_configuration
from .datasets import get_split, split_files
from .errors import Conflict, NotFound
from .models import ChatSession, Configuration, Model, TrainingJob, TrainingMetric
from .schemas import (
    FinishedTraining,
    JobReceipt,
    JobStatus,
    Metric,
    SplitSpec,
    TrainingInput,
)


def create_job(
    db: Session,
    user_id: int,
    configuration_id: int,
    idempotency_key: str,
    *,
    celery_task_id: str | None = None,
) -> JobReceipt:
    """Регистрирует одну попытку. В очередь отправляют только новый job_id после commit."""
    key = idempotency_key.strip()
    if not 1 <= len(key) <= 128:
        raise ValueError("Ключ запроса должен содержать от 1 до 128 символов")
    config = get_configuration(db, user_id, configuration_id, lock=True)
    if (
        config.status != "confirmed"
        or get_split(db, user_id, config.split_id).status != "ready"
    ):
        raise Conflict("Запуск требует подтверждённую конфигурацию и готовый train")
    stmt = (
        insert(TrainingJob)
        .values(
            user_id=user_id,
            configuration_id=configuration_id,
            idempotency_key=key,
            celery_task_id=celery_task_id,
        )
        .on_conflict_do_nothing(constraint="uq_job_key")
        .returning(TrainingJob.id)
    )
    value = db.scalar(stmt)
    if value is not None:
        return JobReceipt(job_id=value, created=True)
    existing = db.scalars(
        select(TrainingJob).where(
            TrainingJob.user_id == user_id, TrainingJob.idempotency_key == key
        )
    ).one()
    if existing.configuration_id != configuration_id:
        raise Conflict("Этот ключ использован для другой конфигурации")
    return JobReceipt(job_id=existing.id, created=False)


def claim_job(db: Session, job_id: int) -> bool:
    """Атомарный захват в доверенном worker. Повторную доставку пропускаем."""
    stmt = (
        update(TrainingJob)
        .where(TrainingJob.id == job_id, TrainingJob.status == "pending")
        .values(status="running", started_at=func.clock_timestamp())
        .returning(TrainingJob.id)
    )
    return db.scalar(stmt) is not None


def _running_input(
    db: Session, job_id: int, *, lock: bool = False
) -> tuple[TrainingJob, TrainingInput]:
    """Загружает запущенное задание и его данные с блокировкой при завершении."""
    stmt = select(TrainingJob).where(TrainingJob.id == job_id)
    if lock:
        stmt = stmt.with_for_update().execution_options(populate_existing=True)
    job = db.scalar(stmt)
    if job is None:
        raise NotFound("Запуск не найден")
    if job.status != "running":
        raise Conflict("Запуск не находится в состоянии running")

    cfg = get_configuration(db, job.user_id, job.configuration_id)
    split = get_split(db, job.user_id, cfg.split_id)
    files = split_files(split)
    payload = WorkerPayload.model_validate(cfg.worker_payload)
    params = payload.config
    if (
        cfg.status != "confirmed"
        or payload.dataset_id != split.dataset_id
        or payload.train_fingerprint != split.train_fingerprint
        or params["label"] != split.target
        or params["problem_type"] != split.problem_type
        or (files.validation is not None and params.get("holdout_frac") is not None)
    ):
        raise Conflict("Задание не соответствует сохранённым данным")
    return job, TrainingInput(
        job_id=job_id,
        split_id=split.id,
        spec=SplitSpec.model_validate(split),
        files=files,
        payload=payload,
    )


def load_training_input(db: Session, job_id: int) -> TrainingInput:
    """Восстанавливает вход только захваченного запуска для доверенного worker."""
    _, inputs = _running_input(db, job_id)
    return inputs


def fail_job(
    db: Session, job_id: int, reason: str, *, before_dispatch: bool = False
) -> None:
    """Останавливает обучение либо ещё не отправленную задачу при отказе брокера."""
    reason = reason.strip()
    if not reason:
        raise ValueError("Укажите безопасную причину сбоя")
    expected = "pending" if before_dispatch else "running"
    stmt = (
        update(TrainingJob)
        .where(TrainingJob.id == job_id, TrainingJob.status == expected)
        .values(
            status="failed",
            finished_at=func.clock_timestamp(),
            error_message=reason,
        )
        .returning(TrainingJob.id)
    )
    if db.scalar(stmt) is None:
        raise Conflict("Запуск уже перешёл в другое состояние")


def complete_job(db: Session, job_id: int, result: FinishedTraining) -> int:
    """Атомарно фиксирует модель, оценки, отчёт и состояние завершения."""
    job, inputs = _running_input(db, job_id, lock=True)
    excluded = {inputs.spec.target, *inputs.payload.ignored_columns}
    expected = [col for col in inputs.files.columns if col.name not in excluded]
    if result.feature_schema != expected:
        raise ValueError("Схема признаков должна соответствовать входу модели")
    if result.model_path != f"models/{job_id}/predictor":
        raise ValueError("Каталог модели не соответствует запуску")
    row = Model(
        training_job_id=job.id,
        user_id=job.user_id,
        name=result.name,
        model_path=result.model_path,
        feature_schema=[c.model_dump(mode="json") for c in result.feature_schema],
    )
    db.add(row)
    db.flush()
    db.add_all(
        TrainingMetric(model_id=row.id, **metric.model_dump())
        for metric in result.metrics
    )
    db.execute(
        update(TrainingJob)
        .where(TrainingJob.id == job.id)
        .values(
            status="completed", finished_at=func.clock_timestamp(), report=result.report
        )
    )
    db.flush()
    return row.id


def dialog_job(db: Session, user_id: int, dialog_id: str) -> JobStatus | None:
    """Находит запуск из чата по ключу dialog:<id конфигурации>, исключая запуски API."""
    row = db.scalar(
        select(TrainingJob)
        .join(Configuration, Configuration.id == TrainingJob.configuration_id)
        .join(ChatSession, ChatSession.id == Configuration.chat_session_id)
        .where(
            ChatSession.session_id == dialog_id,
            ChatSession.user_id == user_id,
            TrainingJob.user_id == user_id,
            TrainingJob.idempotency_key == "dialog:" + cast(Configuration.id, String),
        )
        .order_by(Configuration.version_no.desc())
        .limit(1)
    )
    return JobStatus.model_validate(row) if row is not None else None


def get_job(db: Session, user_id: int, job_id: int) -> JobStatus:
    """Состояние своего запуска для опроса через API."""
    row = db.scalar(
        select(TrainingJob).where(
            TrainingJob.id == job_id, TrainingJob.user_id == user_id
        )
    )
    if row is None:
        raise NotFound("Запуск не найден")
    return JobStatus.model_validate(row)


def get_model(db: Session, user_id: int, model_id: int) -> Model:
    """Читает только собственный опубликованный Predictor."""
    row = db.scalar(
        select(Model)
        .join(TrainingJob)
        .where(
            Model.user_id == user_id,
            Model.id == model_id,
            TrainingJob.status == "completed",
        )
    )
    if row is None:
        raise NotFound("Модель не найдена")
    return row


def list_models(db: Session, user_id: int) -> list[Model]:
    """Модели владельца в порядке публикации."""
    return list(
        db.scalars(
            select(Model)
            .join(TrainingJob)
            .where(Model.user_id == user_id, TrainingJob.status == "completed")
            .order_by(Model.created_at.desc(), Model.id.desc())
        )
    )


def get_results(
    db: Session, user_id: int, job_id: int
) -> tuple[Model, list[Metric], TrainingJob]:
    """Возвращает только завершённый результат. Отчёт находится в job.report."""
    result = db.execute(
        select(TrainingJob, Model)
        .outerjoin(Model)
        .where(TrainingJob.id == job_id, TrainingJob.user_id == user_id)
    ).one_or_none()
    if result is None:
        raise NotFound("Запуск не найден")
    job, model = result
    if job.status != "completed" or model is None:
        raise Conflict("Результат ещё не опубликован")
    rows = db.scalars(
        select(TrainingMetric)
        .where(TrainingMetric.model_id == model.id)
        .order_by(TrainingMetric.dataset_part, TrainingMetric.metric_name)
    )
    return model, [Metric.model_validate(row) for row in rows], job


def reserve_redispatch(
    db: Session, user_id: int, job_id: int, expected_task_id: str, new_task_id: str
) -> bool:
    """Меняет ID попытки только для своего ожидающего запуска с прежним ID."""
    if not expected_task_id or not new_task_id or expected_task_id == new_task_id:
        raise ValueError("Нужны разные непустые ID попыток")
    stmt = (
        update(TrainingJob)
        .where(
            TrainingJob.id == job_id,
            TrainingJob.user_id == user_id,
            TrainingJob.status == "pending",
            TrainingJob.celery_task_id == expected_task_id,
        )
        .values(celery_task_id=new_task_id)
        .returning(TrainingJob.id)
    )
    return db.scalar(stmt) is not None
