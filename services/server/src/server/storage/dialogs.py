"""Хранилище сессий диалога; у пары (пользователь, датасет) одна сессия."""

from threading import Lock
from typing import Literal, Protocol, override
from uuid import uuid4

from automl_db.chats import find_chat_by_dialog_id, open_chat, update_chat_status
from automl_db.models import ChatSession
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from server.storage.utils import require_db_session

DialogStatus = Literal["discussion", "awaiting_confirmation", "configuring"]


class DialogRecord(BaseModel):
    """Сессия диалога, уникальная для пары (user_id, dataset_id)."""

    dialog_id: str = Field(min_length=1, description="Серверный UUID диалога")
    user_id: int = Field(description="Владелец сессии из проверенного JWT")
    dataset_id: str = Field(
        min_length=1, description="Датасет, к которому привязан диалог"
    )
    status: DialogStatus = Field(description="Фаза двухфазного цикла агента")
    split_id: int | None = Field(
        default=None, description="Закреплённая версия подготовленных выборок"
    )
    revision: int = Field(
        default=0, ge=0, description="Версия истории для оптимистичной записи"
    )


class DialogStore(Protocol):
    """Интерфейс хранилища сессий диалогов."""

    def get(self, db: Session | None, dialog_id: str) -> DialogRecord | None:
        """Возвращает сессию диалога по ID; None, если сессии нет."""
        ...

    def get_or_create(
        self,
        db: Session | None,
        user_id: int,
        dataset_id: str,
        status: DialogStatus = "discussion",
        *,
        split_id: int | None = None,
    ) -> DialogRecord:
        """
        Возвращает единственную сессию диалога для пары (user_id, dataset_id).

        Повторный вызов для той же пары возвращает существующий диалог;
        новый UUID создаётся только при первом обращении.
        """
        ...

    def update_status(
        self,
        db: Session | None,
        dialog_id: str,
        status: DialogStatus,
        *,
        split_id: int | None = None,
    ) -> DialogRecord:
        """Заменяет фазу диалога; отсутствующий идентификатор - KeyError."""
        ...


class InMemoryDialogStore(DialogStore):
    """Хранилище сессий диалогов в памяти процесса."""

    _lock: Lock

    def __init__(self) -> None:
        """Создаёт пустое хранилище."""
        self._lock = Lock()
        self._records: dict[str, DialogRecord] = {}
        self._pairs: dict[tuple[int, str], str] = {}

    @override
    def get(self, db: Session | None, dialog_id: str) -> DialogRecord | None:
        _ = db

        with self._lock:
            record = self._records.get(dialog_id)

            return record.model_copy(deep=True) if record is not None else None

    @override
    def get_or_create(
        self,
        db: Session | None,
        user_id: int,
        dataset_id: str,
        status: DialogStatus = "discussion",
        *,
        split_id: int | None = None,
    ) -> DialogRecord:
        _ = db

        with self._lock:
            existing = self._pairs.get((user_id, dataset_id))
            if existing is not None:
                return self._records[existing].model_copy(deep=True)

            record = DialogRecord(
                dialog_id=str(uuid4()),
                user_id=user_id,
                dataset_id=dataset_id,
                status=status,
                split_id=split_id,
            )

            self._records[record.dialog_id] = record
            self._pairs[(user_id, dataset_id)] = record.dialog_id

            return record.model_copy(deep=True)

    @override
    def update_status(
        self,
        db: Session | None,
        dialog_id: str,
        status: DialogStatus,
        *,
        split_id: int | None = None,
    ) -> DialogRecord:
        _ = db

        with self._lock:
            record = self._records.get(dialog_id)
            if record is None:
                raise KeyError(f"Сессия диалога не найдена: {dialog_id}")

            update: dict[str, object] = {"status": status}
            if split_id is not None:
                update["split_id"] = split_id

            updated = record.model_copy(update=update)
            self._records[dialog_id] = updated

            return updated.model_copy(deep=True)


class DbDialogStore(DialogStore):
    """Сессии дилогов в таблице chat_sessions."""

    @override
    def get(self, db: Session | None, dialog_id: str) -> DialogRecord | None:
        session = require_db_session(db)

        chat_session = find_chat_by_dialog_id(session, dialog_id)

        return (
            _get_record_from_chat_session(chat_session)
            if chat_session is not None
            else None
        )

    @override
    def get_or_create(
        self,
        db: Session | None,
        user_id: int,
        dataset_id: str,
        status: DialogStatus = "discussion",
        *,
        split_id: int | None = None,
    ) -> DialogRecord:
        session = require_db_session(db)

        chat = open_chat(
            session, user_id, str(uuid4()), dataset_id, split_id, status=status
        )

        return _get_record_from_chat_session(chat)

    @override
    def update_status(
        self,
        db: Session | None,
        dialog_id: str,
        status: DialogStatus,
        *,
        split_id: int | None = None,
    ) -> DialogRecord:
        session = require_db_session(db)

        chat = find_chat_by_dialog_id(session, dialog_id)
        if chat is None:
            raise KeyError(f"Сессия диалога не найдена: {dialog_id}")

        updated = update_chat_status(
            session, chat.user_id, chat.id, status, split_id=split_id
        )

        return _get_record_from_chat_session(updated)


def _get_record_from_chat_session(chat: ChatSession) -> DialogRecord:
    """Переводит строку chat_sessions в запись сессии."""
    if chat.dataset_id is None:
        raise ValueError("Диалог без датасета не поддерживается")

    status: DialogStatus = (
        "discussion"
        if chat.status == "discussion"
        else (
            "awaiting_confirmation"
            if chat.status == "awaiting_confirmation"
            else "configuring"
        )
    )

    return DialogRecord(
        dialog_id=chat.session_id,
        user_id=chat.user_id,
        dataset_id=chat.dataset_id,
        status=status,
        split_id=chat.split_id,
        revision=chat.revision,
    )
