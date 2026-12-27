"""Подготовка train вне графа агента: локально или через пайплайн worker."""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from automl_core.facts import DatasetFacts, prepare_facts
from automl_core.task_definition import TaskDefinition
from automl_db.datasets import create_split, get_dataset, get_facts
from automl_db.models import Dataset
from automl_db.split_plan import Shuffle, SplitPlan
from data_analysis.archive_io import read_csv_table
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, sessionmaker
from worker.prepare_split import run_split_job

from server.service.errors import RawDataMissingError
from server.storage.datasets import DatasetRecord


class PreparedSplit(BaseModel):
    """Результат подготовки: факты и номер версии выборок в БД, если создана."""

    facts: DatasetFacts = Field(description="Полные факты с подготовленным train")
    split_id: int | None = Field(
        default=None,
        description="Версия выборок, опубликованная в БД; локальный режим - None",
    )


TrainPreparer = Callable[[DatasetRecord, TaskDefinition], Awaitable[PreparedSplit]]


async def prepare_facts_from_raw(
    record: DatasetRecord,
    task: TaskDefinition,
    *,
    sep: str = ",",
    encoding: str = "utf-8",
) -> PreparedSplit:
    """
    Читает исходную таблицу и строит полные факты по подтверждённой постановке.

    Упрощение локального режима: вся загруженная таблица считается train,
    разбиение остаётся за worker. Чтение и профилирование выполняются в
    отдельном потоке, чтобы не блокировать цикл событий.
    """
    path = record.raw_data_path
    if path is None:
        raise RawDataMissingError("Исходная таблица не загружена.")

    df = await asyncio.to_thread(read_csv_table, path, sep=sep, encoding=encoding)

    facts = await asyncio.to_thread(
        prepare_facts,
        record.dataset_id,
        record.facts.structure,
        df,
        target=task.target,
        problem_type=task.problem_type,
    )

    return PreparedSplit(facts=facts)


class DbSplitPreparer:
    """Создаёт разбиение в БД и публикует его локальным обработчиком worker."""

    _factory: sessionmaker[Session]
    _storage_root: Path

    def __init__(self, factory: sessionmaker[Session], storage_root: Path) -> None:
        """Хранит фабрику транзакций и общий том файлов."""
        self._factory = factory
        self._storage_root = storage_root

    async def prepare(
        self, record: DatasetRecord, task: TaskDefinition
    ) -> PreparedSplit:
        """Регистрирует версию, готовит выборки вне транзакции и читает факты."""
        with self._factory.begin() as db:
            row = get_dataset(db, record.owner_id, record.dataset_id)

            if row.profile_status != "ready":
                raise ValueError("Нужен готовый профиль структуры")

            split_id = create_split(
                db,
                record.owner_id,
                record.dataset_id,
                self._plan(row, record, task).spec(),
            )

        _ = await asyncio.to_thread(
            run_split_job,
            self._factory,
            self._storage_root,
            record.owner_id,
            split_id,
        )

        with self._factory.begin() as db:
            facts = get_facts(db, record.owner_id, record.dataset_id, split_id)

        return PreparedSplit(facts=facts, split_id=split_id)

    def _plan(
        self, row: Dataset, record: DatasetRecord, task: TaskDefinition
    ) -> SplitPlan:
        """Строит план разбиения по структуре профиля и подтверждённой задаче."""
        columns = record.facts.structure.columns
        categorical = [
            name
            for name, column in columns.items()
            if name != task.target and column.dtype == "category"
        ]

        return SplitPlan(
            target=task.target,
            problem_type=task.problem_type,
            features=[name for name in columns if name != task.target],
            categorical=categorical,
            rule=Shuffle(method="random"),
            sep=row.sep or ",",
            member=row.member,
        )
