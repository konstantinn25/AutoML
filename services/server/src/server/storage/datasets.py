"""Хранилище датасетов и подготовленных фактов; заглушка Metadata DB."""

from pathlib import Path
from threading import Lock
from typing import Protocol

from automl_core.facts import DatasetFacts
from pydantic import BaseModel, Field


class DatasetRecord(BaseModel):
    """Датасет пользователя с текущими фактами и ссылкой на исходные данные."""

    dataset_id: str = Field(
        min_length=1,
        max_length=128,
        description="Идентификатор датасета",
    )
    owner_id: str = Field(
        min_length=1,
        description="Владелец датасета; заглушка внешнего ключа users в БД",
    )
    facts: DatasetFacts = Field(
        description=(
            "Структурный профиль; после подтверждения постановки задачи - "
            "полные факты с подготовленным train"
        ),
    )
    raw_data_path: Path | None = Field(
        default=None,
        description=(
            "Путь к исходному CSV/ZIP; заглушка File Storage, нужна для "
            "подготовки train. Отладочные факты без исходной таблицы - None"
        ),
    )


class DatasetStore(Protocol):
    """Интерфейс для последующей замены памяти на Metadata DB."""

    def register(self, record: DatasetRecord) -> None:
        """Регистрирует датасет; повторная регистрация под тем же ID запрещена."""
        ...

    def get(self, dataset_id: str, user_id: str) -> DatasetRecord | None:
        """Возвращает запись только владельцу; иначе None."""
        ...

    def update_facts(self, dataset_id: str, facts: DatasetFacts) -> DatasetRecord:
        """Заменяет факты после подготовки train; отсутствующий ID - KeyError."""
        ...


class InMemoryDatasetStore:
    """Регистрация выполняется доверенным кодом, не через инструменты LLM."""

    _lock: Lock

    def __init__(self) -> None:
        """Создаёт пустое хранилище."""
        self._lock = Lock()
        self._records: dict[str, DatasetRecord] = {}

    def register(self, record: DatasetRecord) -> None:
        """Регистрирует запись; повторная регистрация под тем же ID запрещена."""
        with self._lock:
            if record.dataset_id in self._records:
                raise ValueError(
                    "ID уже зарегистрирован; для новой версии используйте новый ID"
                )

            self._records[record.dataset_id] = record.model_copy(deep=True)

    def get(self, dataset_id: str, user_id: str) -> DatasetRecord | None:
        """Возвращает копию записи владельцу; другому пользователю - None."""
        with self._lock:
            record = self._records.get(dataset_id)
            if record is None or record.owner_id != user_id:
                return None

            return record.model_copy(deep=True)

    def update_facts(self, dataset_id: str, facts: DatasetFacts) -> DatasetRecord:
        """Заменяет факты датасета; отсутствующий ID - KeyError."""
        with self._lock:
            record = self._records.get(dataset_id)
            if record is None:
                raise KeyError(f"Датасет не зарегистрирован: {dataset_id}")

            updated = record.model_copy(update={"facts": facts})
            self._records[dataset_id] = updated

            return updated.model_copy(deep=True)
