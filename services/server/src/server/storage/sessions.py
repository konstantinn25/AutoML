"""Хранилище сессий диалога; у пары (пользователь, датасет) одна сессия."""

from threading import Lock
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

SessionStatus = Literal[
    "discussion",
    "awaiting_confirmation",
    "configuring",
    "config_ready",
    "training",
]


class SessionRecord(BaseModel):
    """Сессия диалога, уникальная для пары (user_id, dataset_id)."""

    session_id: str = Field(min_length=1, description="Серверный UUID сессии")
    user_id: str = Field(min_length=1, description="Владелец сессии")
    dataset_id: str = Field(
        min_length=1, description="Датасет, к которому привязан диалог"
    )
    status: SessionStatus = Field(
        description=(
            "Фаза цикла: обсуждение, подтверждение задачи, подготовка train, "
            "конфигурация, готовность к запуску, обучение"
        ),
    )


class SessionStore(Protocol):
    """Хранилище сессий; точка замены in-memory реализации на Metadata DB."""

    def get(self, session_id: str) -> SessionRecord | None:
        """Возвращает сессию по идентификатору; None, если сессии нет."""
        ...

    def get_or_create(
        self,
        user_id: str,
        dataset_id: str,
        status: SessionStatus = "discussion",
    ) -> SessionRecord:
        """
        Возвращает единственную сессию пары (user_id, dataset_id).

        Повторный вызов для той же пары возвращает существующую сессию;
        новый UUID создаётся только при первом обращении.
        """
        ...

    def list_for_user(self, user_id: str) -> list[SessionRecord]:
        """Возвращает сессии пользователя в порядке создания."""
        ...

    def update_status(self, session_id: str, status: SessionStatus) -> SessionRecord:
        """Заменяет фазу сессии; отсутствующий идентификатор - KeyError."""
        ...


class InMemorySessionStore:
    """Хранилище сессий в памяти процесса; заглушка таблицы sessions в БД."""

    _lock: Lock

    def __init__(self) -> None:
        """Создаёт пустое хранилище."""
        self._lock = Lock()
        self._records: dict[str, SessionRecord] = {}
        self._pairs: dict[tuple[str, str], str] = {}

    def get(self, session_id: str) -> SessionRecord | None:
        """Возвращает копию сессии; None, если сессии нет."""
        with self._lock:
            record = self._records.get(session_id)

            return record.model_copy(deep=True) if record is not None else None

    def get_or_create(
        self,
        user_id: str,
        dataset_id: str,
        status: SessionStatus = "discussion",
    ) -> SessionRecord:
        """Создаёт сессию с UUID или возвращает существующую сессию пары."""
        with self._lock:
            existing = self._pairs.get((user_id, dataset_id))
            if existing is not None:
                return self._records[existing].model_copy(deep=True)

            record = SessionRecord(
                session_id=str(uuid4()),
                user_id=user_id,
                dataset_id=dataset_id,
                status=status,
            )

            self._records[record.session_id] = record
            self._pairs[(user_id, dataset_id)] = record.session_id

            return record.model_copy(deep=True)

    def update_status(self, session_id: str, status: SessionStatus) -> SessionRecord:
        """Заменяет фазу сессии; отсутствующий идентификатор - KeyError."""
        with self._lock:
            record = self._records.get(session_id)
            if record is None:
                raise KeyError(f"Сессия не найдена: {session_id}")

            updated = record.model_copy(update={"status": status})
            self._records[session_id] = updated

            return updated.model_copy(deep=True)

    def list_for_user(self, user_id: str) -> list[SessionRecord]:
        """Возвращает копии сессий пользователя в порядке создания."""
        with self._lock:
            return [
                record.model_copy(deep=True)
                for record in self._records.values()
                if record.user_id == user_id
            ]
