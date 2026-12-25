"""Хранилище истории чата в памяти процесса."""

from langchain_core.messages import AnyMessage


class InMemoryChatStore:
    """
    Хранилище истории в памяти процесса
    """

    def __init__(self) -> None:
        """Создаёт пустое хранилище"""
        self._sessions: dict[str, list[AnyMessage]] = {}

    def load_history(self, session_id: str) -> list[AnyMessage]:
        """Возвращает копию истории сессии; пустой список, если сессии нет"""
        return list(self._sessions.get(session_id, []))

    def save(self, session_id: str, messages: list[AnyMessage]) -> None:
        """Полностью заменяет историю сессии"""
        self._sessions[session_id] = list(messages)
