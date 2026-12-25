"""Интерфейс хранилища истории чата."""

from typing import Protocol

from langchain_core.messages import AnyMessage


class ChatStore(Protocol):
    """
    Хранилище истории чата по идентификатору сессии.

    Точка замены in-memory реализации на БД без изменения остального кода.
    """

    def load_history(self, session_id: str) -> list[AnyMessage]:
        """Возвращает историю сессии; пустой список, если сессии нет"""
        ...

    def save(self, session_id: str, messages: list[AnyMessage]) -> None:
        """Полностью заменяет историю сессии"""
        ...
