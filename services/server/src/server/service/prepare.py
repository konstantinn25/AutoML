"""Подготовка train вне графа агента; заглушка задачи worker'у."""

import asyncio
from collections.abc import Awaitable, Callable

from automl_core.facts import DatasetFacts, prepare_facts
from automl_core.task_definition import TaskDefinition
from data_analysis.archive_io import read_csv_table

from server.service.errors import RawDataMissingError
from server.storage.datasets import DatasetRecord

TrainPreparer = Callable[[DatasetRecord, TaskDefinition], Awaitable[DatasetFacts]]


async def prepare_facts_from_raw(
    record: DatasetRecord,
    task: TaskDefinition,
    *,
    sep: str = ",",
    encoding: str = "utf-8",
) -> DatasetFacts:
    """
    Читает исходную таблицу и строит полные факты по подтверждённой постановке.

    Упрощение целевой архитектуры: вся загруженная таблица считается train,
    разбиение остаётся за worker. Чтение и профилирование выполняются в
    отдельном потоке, чтобы не блокировать цикл событий.
    """
    path = record.raw_data_path
    if path is None:
        raise RawDataMissingError("Исходная таблица не загружена.")

    df = await asyncio.to_thread(read_csv_table, path, sep=sep, encoding=encoding)

    return await asyncio.to_thread(
        prepare_facts,
        record.dataset_id,
        record.facts.structure,
        df,
        target=task.target,
        problem_type=task.problem_type,
    )
