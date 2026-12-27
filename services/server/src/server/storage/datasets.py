"""Хранилище датасетов и подготовленных фактов."""

from pathlib import Path
from threading import Lock
from typing import Protocol, override

from automl_core.facts import DatasetFacts
from automl_db.datasets import get_dataset, get_facts
from automl_db.errors import NotFound
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from server.storage.utils import require_db_session


class DatasetRecord(BaseModel):
    """Датасет пользователя с текущими фактами и ссылкой на исходные данные."""

    dataset_id: str = Field(
        min_length=1,
        max_length=128,
        description="Идентификатор датасета",
    )
    owner_id: int = Field(description="Владелец датасета из проверенного JWT")
    facts: DatasetFacts = Field(
        description=(
            "Структурный профиль; после подтверждения постановки задачи - "
            "полные факты с подготовленным train"
        ),
    )
    split_id: int | None = Field(
        default=None,
        description="Версия выборок, снимок которой использован для фактов",
    )
    raw_data_path: Path | None = Field(
        default=None,
        description=(
            "Путь к исходному CSV/ZIP; заглушка File Storage, нужна для "
            "подготовки train. Отладочные факты без исходной таблицы - None"
        ),
    )


class DatasetStore(Protocol):
    """Интерфейс хранилища датасетов."""

    def register(self, db: Session | None, record: DatasetRecord) -> None:
        """Регистрирует датасет; повторная регистрация под тем же ID запрещена."""
        ...

    def get(
        self,
        db: Session | None,
        dataset_id: str,
        user_id: int,
        *,
        split_id: int | None = None,
    ) -> DatasetRecord | None:
        """Возвращает запись только владельцу; иначе None."""
        ...

    def update_facts(
        self,
        db: Session | None,
        dataset_id: str,
        user_id: int,
        facts: DatasetFacts,
        *,
        split_id: int | None = None,
    ) -> DatasetRecord:
        """Заменяет факты после подготовки train; отсутствующий ID - KeyError."""
        ...


class InMemoryDatasetStore(DatasetStore):
    """Хранилище датасетов в памяти процесса."""

    _lock: Lock

    def __init__(self) -> None:
        """Создаёт пустое хранилище."""
        self._lock = Lock()
        self._records: dict[str, DatasetRecord] = {}

    @override
    def register(self, db: Session | None, record: DatasetRecord) -> None:
        _ = db

        with self._lock:
            if record.dataset_id in self._records:
                raise ValueError(
                    "ID уже зарегистрирован; для новой версии используйте новый ID"
                )

            self._records[record.dataset_id] = record.model_copy(deep=True)

    @override
    def get(
        self,
        db: Session | None,
        dataset_id: str,
        user_id: int,
        *,
        split_id: int | None = None,
    ) -> DatasetRecord | None:
        _ = db, split_id

        with self._lock:
            record = self._records.get(dataset_id)
            if record is None or record.owner_id != user_id:
                return None

            return record.model_copy(deep=True)

    @override
    def update_facts(
        self,
        db: Session | None,
        dataset_id: str,
        user_id: int,
        facts: DatasetFacts,
        *,
        split_id: int | None = None,
    ) -> DatasetRecord:
        _ = db, user_id

        with self._lock:
            record = self._records.get(dataset_id)
            if record is None:
                raise KeyError(f"Датасет не зарегистрирован: {dataset_id}")

            updated = record.model_copy(update={"facts": facts, "split_id": split_id})
            self._records[dataset_id] = updated

            return updated.model_copy(deep=True)


class DbDatasetStore(DatasetStore):
    """Хранилище датасетов в таблице Datasets"""

    _storage_root: Path

    def __init__(self, storage_root: Path) -> None:
        """Хранит общий том файлов."""
        self._storage_root = storage_root.resolve()

    @override
    def register(self, db: Session | None, record: DatasetRecord) -> None:
        """В режиме БД датасеты создаются только загрузкой POST /datasets."""
        _ = db, record

        raise NotImplementedError(
            "В режиме PostgreSQL датасет создаётся загрузкой через POST /datasets"
        )

    @override
    def get(
        self,
        db: Session | None,
        dataset_id: str,
        user_id: int,
        *,
        split_id: int | None = None,
    ) -> DatasetRecord | None:
        """Возвращает запись владельца со снимком фактов; иначе None."""
        session = require_db_session(db)

        try:
            row = get_dataset(session, user_id, dataset_id)
            facts = get_facts(session, user_id, dataset_id, split_id)
        except NotFound:
            return None

        return DatasetRecord(
            dataset_id=row.id,
            owner_id=row.user_id,
            facts=facts,
            split_id=split_id,
            raw_data_path=self._source_path(row.source_path),
        )

    @override
    def update_facts(
        self,
        db: Session | None,
        dataset_id: str,
        user_id: int,
        facts: DatasetFacts,
        *,
        split_id: int | None = None,
    ) -> DatasetRecord:
        """Проверяет опубликованный снимок и возвращает запись с ним."""
        session = require_db_session(db)

        stored = get_facts(session, user_id, dataset_id, split_id)
        if facts != stored:
            raise ValueError("Факты не соответствуют опубликованному снимку")

        row = get_dataset(session, user_id, dataset_id)

        return DatasetRecord(
            dataset_id=row.id,
            owner_id=row.user_id,
            facts=stored,
            split_id=split_id,
            raw_data_path=self._source_path(row.source_path),
        )

    def _source_path(self, key: str) -> Path | None:
        """Путь исходника на общем томе; ключу БД доверять после проверки."""
        path = (self._storage_root / key).resolve()

        if not path.is_relative_to(self._storage_root):
            return None

        return path
