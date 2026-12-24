"""Хранилище истории чата."""

from typing import Protocol, override

from automl_core.training_request import TrainingRequest
from automl_db.chats import find_chat_by_dialog_id, load_messages, save_messages
from automl_db.configurations import save_draft
from automl_db.errors import NotFound
from langchain_core.messages import AnyMessage
from pydantic import TypeAdapter
from sqlalchemy.orm import Session

from server.storage.utils import require_db_session

_MESSAGE_CODEC = TypeAdapter(list[AnyMessage])


class MessagesStore(Protocol):
    """Хранилище сообщений по идентификатору сессии."""

    def load_history(
        self, db: Session | None, user_id: int, dialog_id: str
    ) -> list[AnyMessage]:
        """Возвращает историю сообщений; пустой список, если сессии диалога нет"""
        ...

    def save(
        self,
        db: Session | None,
        user_id: int,
        dialog_id: str,
        messages: list[AnyMessage],
        *,
        draft: TrainingRequest | None = None,
    ) -> int | None:
        """
        Полностью заменяет историю сессии диалога.

        ``draft`` - проверенный запрос обучения текущего хода; хранилище
        сохраняет его вместе с историей и возвращает номер версии настроек
        либо ``None``, если сохранять черновик не требовалось.
        """
        ...


class InMemoryMessagesStore(MessagesStore):
    """
    Хранилище сообщений в памяти процесса
    """

    def __init__(self) -> None:
        """Создаёт пустое хранилище"""
        self._dialogs: dict[str, list[AnyMessage]] = {}

    @override
    def load_history(
        self, db: Session | None, user_id: int, dialog_id: str
    ) -> list[AnyMessage]:
        _ = db, user_id

        return list(self._dialogs.get(dialog_id, []))

    @override
    def save(
        self,
        db: Session | None,
        user_id: int,
        dialog_id: str,
        messages: list[AnyMessage],
        *,
        draft: TrainingRequest | None = None,
    ) -> int | None:
        _ = db, user_id, draft

        self._dialogs[dialog_id] = list(messages)

        return None


class DbMessagesStore(MessagesStore):
    """История сообщений в таблице messages с ревизией chat_sessions."""

    @override
    def load_history(
        self, db: Session | None, user_id: int, dialog_id: str
    ) -> list[AnyMessage]:
        session = require_db_session(db)

        chat = find_chat_by_dialog_id(session, dialog_id)

        if chat is None or chat.user_id != user_id:
            return []

        stored = load_messages(session, user_id, chat.id)

        return _MESSAGE_CODEC.validate_python(stored)

    @override
    def save(
        self,
        db: Session | None,
        user_id: int,
        dialog_id: str,
        messages: list[AnyMessage],
        *,
        draft: TrainingRequest | None = None,
    ) -> int | None:
        session = require_db_session(db)

        chat = find_chat_by_dialog_id(session, dialog_id)

        if chat is None or chat.user_id != user_id:
            raise NotFound("Чат не найден")

        _ = save_messages(
            session,
            user_id,
            chat.id,
            chat.revision,
            [message.model_dump(mode="json") for message in messages],
        )

        if draft is None:
            return None

        return save_draft(session, user_id, chat.id, draft)
