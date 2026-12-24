"""Юнит-тесты двухфазного цикла DialogService."""

import asyncio
from collections.abc import Callable
from pathlib import Path

import pytest
from automl_core.facts import DatasetFacts
from data_analysis.dataset_profile import ColumnProfile, DatasetProfile
from langchain_core.messages import AIMessage
from server.agent.tool_events import ToolUsageEvent
from server.service.dialog import DialogService, TurnResult
from server.service.errors import (
    InvalidSessionStateError,
    RawDataMissingError,
    SessionOwnershipError,
    UnknownDatasetError,
    UnknownSessionError,
)
from server.service.graphs import GraphRegistry
from server.service.prepare import prepare_facts_from_raw
from server.service.registration import register_raw_dataset
from server.service.worker import WorkerStub
from server.storage.chats import InMemoryChatStore
from server.storage.datasets import DatasetRecord, InMemoryDatasetStore
from server.storage.sessions import InMemorySessionStore

from tests.conftest import (
    TEST_DATASET_ID,
    TEST_USERNAME,
    ScriptedChatModel,
    write_raw_dataset,
)

_SUBMIT_TASK = AIMessage(
    content="",
    tool_calls=[
        {
            "name": "submit_task",
            "args": {"target": "label", "problem_type": "binary"},
            "id": "task1",
        }
    ],
)

_SUBMIT_CONFIG = AIMessage(
    content="",
    tool_calls=[
        {
            "name": "submit_config",
            "args": {"target": "label", "task_type": "binary"},
            "id": "config1",
        }
    ],
)


def build_service(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
    responses: list[AIMessage],
    *,
    dataset_name: str = TEST_DATASET_ID,
) -> tuple[DialogService, InMemoryDatasetStore, InMemorySessionStore, WorkerStub]:
    """Собирает сервис диалога с одним датасетом из временного CSV."""
    datasets = InMemoryDatasetStore()
    sessions = InMemorySessionStore()
    worker = WorkerStub()

    _ = register_raw_dataset(
        datasets,
        write_raw_dataset(tmp_path, dataset_name),
        owner_id=TEST_USERNAME,
    )

    dialog = DialogService(
        chats=InMemoryChatStore(),
        sessions=sessions,
        datasets=datasets,
        graphs=GraphRegistry(lambda: make_llm(responses), 8),
        preparer=prepare_facts_from_raw,
        worker=worker,
    )

    return dialog, datasets, sessions, worker


def test_full_two_phase_flow(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Ход с постановкой задачи, подтверждение и ход с полным набором тулов"""
    dialog, datasets, _, _ = build_service(
        tmp_path,
        make_llm,
        [_SUBMIT_TASK, AIMessage(content="Конфигурация готова")],
    )

    session = dialog.start_session(TEST_USERNAME, TEST_DATASET_ID)
    assert session.status == "discussion"

    first: TurnResult = asyncio.run(
        dialog.run_turn(session.session_id, TEST_USERNAME, "Поставь задачу")
    )

    assert first.task is not None
    assert first.task.target == "label"
    assert first.tool_events[0].name == "submit_task"

    updated = asyncio.run(dialog.confirm_task(session.session_id, TEST_USERNAME))
    assert updated.status == "configuring"

    record = datasets.get(TEST_DATASET_ID, TEST_USERNAME)
    assert record is not None
    assert record.facts.train is not None

    second: TurnResult = asyncio.run(
        dialog.run_turn(session.session_id, TEST_USERNAME, "Продолжай")
    )

    assert second.reply == "Конфигурация готова"
    assert second.task is None


def test_run_turn_pushes_tool_events_to_callback(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """События тулов доставляются подписчику в момент исполнения хода"""
    dialog, _, _, _ = build_service(
        tmp_path,
        make_llm,
        [_SUBMIT_TASK, AIMessage(content="Готово")],
    )

    received: list[ToolUsageEvent] = []

    async def collect(event: ToolUsageEvent) -> None:
        received.append(event)

    session = dialog.start_session(TEST_USERNAME, TEST_DATASET_ID)
    result: TurnResult = asyncio.run(
        dialog.run_turn(
            session.session_id,
            TEST_USERNAME,
            "Поставь задачу",
            on_tool_event=collect,
        )
    )

    assert [event.name for event in received] == ["submit_task"]
    assert [event.name for event in result.tool_events] == ["submit_task"]


def test_start_session_is_idempotent(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Повторный старт возвращает ту же сессию пары"""
    dialog, _, _, _ = build_service(tmp_path, make_llm, [AIMessage(content="ok")])

    first = dialog.start_session(TEST_USERNAME, TEST_DATASET_ID)
    second = dialog.start_session(TEST_USERNAME, TEST_DATASET_ID)

    assert second.session_id == first.session_id


def test_confirm_requires_awaiting_status(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Подтверждение без постановки задачи отклоняется по фазе сессии"""
    dialog, _, _, _ = build_service(tmp_path, make_llm, [AIMessage(content="ok")])

    session = dialog.start_session(TEST_USERNAME, TEST_DATASET_ID)

    with pytest.raises(InvalidSessionStateError):
        _ = asyncio.run(dialog.confirm_task(session.session_id, TEST_USERNAME))


def test_confirm_requires_task_in_history(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Подтверждение без тула submit_task в истории отклоняется"""
    dialog, _, sessions, _ = build_service(
        tmp_path, make_llm, [AIMessage(content="ok")]
    )

    session = dialog.start_session(TEST_USERNAME, TEST_DATASET_ID)
    _ = sessions.update_status(session.session_id, "awaiting_confirmation")

    with pytest.raises(InvalidSessionStateError, match="не найдена"):
        _ = asyncio.run(dialog.confirm_task(session.session_id, TEST_USERNAME))


def test_confirm_without_raw_data_rejected(
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Подтверждение для фактов без исходной таблицы отклоняется"""
    datasets = InMemoryDatasetStore()
    datasets.register(
        DatasetRecord(
            dataset_id="debug",
            owner_id=TEST_USERNAME,
            facts=_prepared_structure_only("debug"),
        )
    )

    dialog = DialogService(
        chats=InMemoryChatStore(),
        sessions=InMemorySessionStore(),
        datasets=datasets,
        graphs=GraphRegistry(lambda: make_llm([_SUBMIT_TASK]), 8),
        preparer=prepare_facts_from_raw,
        worker=WorkerStub(),
    )

    session = dialog.start_session(TEST_USERNAME, "debug")
    _ = asyncio.run(
        dialog.run_turn(session.session_id, TEST_USERNAME, "Поставь задачу")
    )

    with pytest.raises(RawDataMissingError):
        _ = asyncio.run(dialog.confirm_task(session.session_id, TEST_USERNAME))


def test_foreign_user_denied(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Чужая сессия и чужой датасет недоступны"""
    dialog, _, _, _ = build_service(tmp_path, make_llm, [AIMessage(content="ok")])

    session = dialog.start_session(TEST_USERNAME, TEST_DATASET_ID)

    with pytest.raises(SessionOwnershipError):
        _ = asyncio.run(dialog.run_turn(session.session_id, "intruder", "Привет"))

    with pytest.raises(UnknownDatasetError):
        _ = dialog.start_session("intruder", TEST_DATASET_ID)


def test_unknown_session_denied(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Ход по несуществующей сессии отклоняется"""
    dialog, _, _, _ = build_service(tmp_path, make_llm, [AIMessage(content="ok")])

    with pytest.raises(UnknownSessionError):
        _ = asyncio.run(dialog.run_turn("missing", TEST_USERNAME, "Привет"))


def test_submit_config_ready_then_launch_sends_payload_to_worker(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """submit_config переводит сессию в config_ready; запуск уходит в worker."""
    dialog, datasets, sessions, worker = build_service(
        tmp_path,
        make_llm,
        [_SUBMIT_TASK, _SUBMIT_CONFIG],
    )

    session = dialog.start_session(TEST_USERNAME, TEST_DATASET_ID)

    _ = asyncio.run(
        dialog.run_turn(session.session_id, TEST_USERNAME, "Поставь задачу")
    )
    _ = asyncio.run(dialog.confirm_task(session.session_id, TEST_USERNAME))

    result: TurnResult = asyncio.run(
        dialog.run_turn(session.session_id, TEST_USERNAME, "Собери конфигурацию")
    )

    record = sessions.get(session.session_id)

    assert result.config is not None
    assert record is not None
    assert record.status == "config_ready"

    updated = dialog.launch_training(session.session_id, TEST_USERNAME)

    assert updated.status == "training"

    launched = worker.get(session.session_id)

    assert launched is not None
    assert launched.dataset_id == TEST_DATASET_ID
    assert launched.train_fingerprint == result.config.train_fingerprint

    stored = datasets.get(TEST_DATASET_ID, TEST_USERNAME)

    assert stored is not None
    assert stored.facts.train is not None


def test_launch_requires_config_ready(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Запуск обучения без конфигурации отклоняется по фазе сессии"""
    dialog, _, _, worker = build_service(
        tmp_path,
        make_llm,
        [AIMessage(content="ok")],
    )

    session = dialog.start_session(TEST_USERNAME, TEST_DATASET_ID)

    with pytest.raises(InvalidSessionStateError, match="Нет конфигурации"):
        _ = dialog.launch_training(session.session_id, TEST_USERNAME)

    assert worker.get(session.session_id) is None


def test_launch_requires_config_in_history(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Запуск обучения без тула submit_config в истории отклоняется"""
    dialog, _, sessions, _ = build_service(
        tmp_path,
        make_llm,
        [AIMessage(content="ok")],
    )

    session = dialog.start_session(TEST_USERNAME, TEST_DATASET_ID)
    _ = sessions.update_status(session.session_id, "config_ready")

    with pytest.raises(InvalidSessionStateError, match="не найдена"):
        _ = dialog.launch_training(session.session_id, TEST_USERNAME)


def test_config_resubmission_returns_to_config_ready(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """После запуска пользователь может попросить агента обновить конфигурацию."""
    dialog, _, sessions, worker = build_service(
        tmp_path,
        make_llm,
        [_SUBMIT_TASK, _SUBMIT_CONFIG],
    )

    session = dialog.start_session(TEST_USERNAME, TEST_DATASET_ID)
    _ = asyncio.run(
        dialog.run_turn(session.session_id, TEST_USERNAME, "Поставь задачу")
    )
    _ = asyncio.run(dialog.confirm_task(session.session_id, TEST_USERNAME))
    _ = asyncio.run(
        dialog.run_turn(session.session_id, TEST_USERNAME, "Собери конфигурацию")
    )
    _ = dialog.launch_training(session.session_id, TEST_USERNAME)

    _ = asyncio.run(
        dialog.run_turn(session.session_id, TEST_USERNAME, "Обнови конфигурацию")
    )

    record = sessions.get(session.session_id)

    assert record is not None
    assert record.status == "config_ready"

    updated = dialog.launch_training(session.session_id, TEST_USERNAME)

    assert updated.status == "training"
    assert worker.get(session.session_id) is not None


def _prepared_structure_only(dataset_id: str) -> DatasetFacts:
    """Структурные факты без train и без исходной таблицы."""
    numeric = ColumnProfile(
        dtype="int64", kind="numeric", n_missing=0, n_unique=4, max_frequency=1
    )
    label = ColumnProfile(
        dtype="int64", kind="categorical", n_missing=0, n_unique=2, max_frequency=2
    )

    return DatasetFacts(
        dataset_id=dataset_id,
        structure=DatasetProfile(
            scope="structure",
            n_rows=4,
            n_duplicate_rows=0,
            columns={"a": numeric, "label": label},
        ),
    )
