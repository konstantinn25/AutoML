"""
Хранилище истории диалогов в памяти процесса.

Точка замены in-memory реализации на БД.
"""

from typing import Protocol

from langchain_core.messages import AnyMessage


class ChatStore(Protocol):
    """Хранилище истории сообщений по идентификатору сессии."""

    def load_history(self, session_id: str) -> list[AnyMessage]:
        """Возвращает историю сессии; пустой список, если истории нет"""
        ...

    def save(self, session_id: str, messages: list[AnyMessage]) -> None:
        """Полностью заменяет историю сессии"""
        ...


class InMemoryChatStore:
    """История сообщений в памяти процесса."""

    def __init__(self) -> None:
        """Создаёт пустое хранилище"""
        self._history: dict[str, list[AnyMessage]] = {}

    def load_history(self, session_id: str) -> list[AnyMessage]:
        """Возвращает копию истории сессии; пустой список, если истории нет."""
        return list(self._history.get(session_id, []))

    def save(self, session_id: str, messages: list[AnyMessage]) -> None:
        """Полностью заменяет историю сессии."""
        self._history[session_id] = list(messages)
