"""Отправка обучения в Celery и локальный режим без БД."""

from threading import Lock

from automl_core.worker_payload import WorkerPayload
from automl_db.configurations import confirm_configuration
from automl_db.models import ChatSession, Configuration
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from server.celery_client import create_celery_client
from server.service.errors import DialogError, InvalidDialogStateError
from server.training_dispatch import DispatchUncertain, enqueue_training


class WorkerStub:
    """Принимает конфигурации на запуск; точка замены на очередь к worker."""

    _lock: Lock
    _payloads: dict[str, WorkerPayload]

    def __init__(self) -> None:
        """Создаёт пустой реестр принятых конфигураций."""
        self._lock = Lock()
        self._payloads = {}

    def submit(self, dialog_id: str, payload: WorkerPayload) -> None:
        """Принимает конфигурацию сессии; повторный запуск перезаписывает payload."""
        with self._lock:
            self._payloads[dialog_id] = payload.model_copy(deep=True)

    def get(self, dialog_id: str) -> WorkerPayload | None:
        """Возвращает копию принятой конфигурации; None, если запуск не выполнялся."""
        with self._lock:
            payload = self._payloads.get(dialog_id)

            return payload.model_copy(deep=True) if payload is not None else None


class QueueError(DialogError):
    """Ошибка публикации задания из диалога."""

    status_code = 503
    detail = "Очередь обучения не настроена"


def submit_dialog(
    factory: sessionmaker[Session], user_id: int, dialog_id: str, payload: WorkerPayload
) -> int:
    """Подтверждает последнюю версию до регистрации задания в отдельной транзакции."""
    try:
        client = create_celery_client()
    except ValidationError:
        raise QueueError() from None

    with client:
        with factory.begin() as db:
            config = db.scalar(
                select(Configuration)
                .join(ChatSession, ChatSession.id == Configuration.chat_session_id)
                .where(
                    ChatSession.session_id == dialog_id,
                    ChatSession.user_id == user_id,
                    Configuration.user_id == user_id,
                    Configuration.split_id == ChatSession.split_id,
                )
                .order_by(Configuration.version_no.desc())
                .limit(1)
                .with_for_update()
            )
            if (
                config is None
                or WorkerPayload.model_validate(config.worker_payload) != payload
            ):
                raise InvalidDialogStateError("Конфигурация изменилась или отсутствует")
            cid = config.id
            if config.status == "draft":
                confirm_configuration(db, user_id, cid)
            elif config.status != "confirmed":
                raise InvalidDialogStateError("Конфигурация недоступна")

        try:
            receipt = enqueue_training(
                factory,
                client,
                user_id=user_id,
                configuration_id=cid,
                idempotency_key=f"dialog:{cid}",
            )
        except DispatchUncertain as exc:
            raise QueueError(
                f"Отправка не подтверждена. Проверьте /training/{exc.job_id}"
            ) from None
        return receipt.job_id
