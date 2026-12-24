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
from server.service.graphs import CachedGraphBuilder
from server.service.prepare import prepare_facts_from_raw
from server.service.registration import register_raw_dataset
from server.storage.datasets import DatasetRecord, InMemoryDatasetStore
from server.storage.dialogs import InMemoryDialogStore
from server.storage.messages import InMemoryMessagesStore

from tests.conftest import (
    TEST_DATASET_ID,
    TEST_USER_ID,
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


def build_service(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
    responses: list[AIMessage],
    *,
    dataset_name: str = TEST_DATASET_ID,
) -> tuple[DialogService, InMemoryDatasetStore, InMemoryDialogStore]:
    """Собирает сервис диалога с одним датасетом из временного CSV."""
    datasets = InMemoryDatasetStore()
    sessions = InMemoryDialogStore()

    _ = register_raw_dataset(
        datasets,
        write_raw_dataset(tmp_path, dataset_name),
        owner_id=TEST_USER_ID,
    )

    dialog = DialogService(
        messages=InMemoryMessagesStore(),
        dialogs=sessions,
        datasets=datasets,
        graphs=CachedGraphBuilder(lambda: make_llm(responses), 8),
        preparer=prepare_facts_from_raw,
    )

    return dialog, datasets, sessions


def test_full_two_phase_flow(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Ход с постановкой задачи, подтверждение и ход с полным набором тулов"""
    dialog, datasets, _ = build_service(
        tmp_path,
        make_llm,
        [_SUBMIT_TASK, AIMessage(content="Конфигурация готова")],
    )

    session = dialog.start_dialog_session(None, TEST_USER_ID, TEST_DATASET_ID)
    assert session.status == "discussion"

    first: TurnResult = asyncio.run(
        dialog.run_turn(None, session.dialog_id, TEST_USER_ID, "Поставь задачу")
    )

    assert first.task is not None
    assert first.task.target == "label"
    assert first.tool_events[0].name == "submit_task"

    updated = asyncio.run(dialog.confirm_task(None, session.dialog_id, TEST_USER_ID))
    assert updated.status == "configuring"

    record = datasets.get(None, TEST_DATASET_ID, TEST_USER_ID)
    assert record is not None
    assert record.facts.train is not None

    second: TurnResult = asyncio.run(
        dialog.run_turn(None, session.dialog_id, TEST_USER_ID, "Продолжай")
    )

    assert second.reply == "Конфигурация готова"
    assert second.task is None


def test_run_turn_pushes_tool_events_to_callback(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """События тулов доставляются подписчику в момент исполнения хода"""
    dialog, _, _ = build_service(
        tmp_path,
        make_llm,
        [_SUBMIT_TASK, AIMessage(content="Готово")],
    )

    received: list[ToolUsageEvent] = []

    async def collect(event: ToolUsageEvent) -> None:
        received.append(event)

    session = dialog.start_dialog_session(None, TEST_USER_ID, TEST_DATASET_ID)
    result: TurnResult = asyncio.run(
        dialog.run_turn(
            None,
            session.dialog_id,
            TEST_USER_ID,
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
    dialog, _, _ = build_service(tmp_path, make_llm, [AIMessage(content="ok")])

    first = dialog.start_dialog_session(None, TEST_USER_ID, TEST_DATASET_ID)
    second = dialog.start_dialog_session(None, TEST_USER_ID, TEST_DATASET_ID)

    assert second.dialog_id == first.dialog_id


def test_confirm_requires_awaiting_status(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Подтверждение без постановки задачи отклоняется по фазе сессии"""
    dialog, _, _ = build_service(tmp_path, make_llm, [AIMessage(content="ok")])

    session = dialog.start_dialog_session(None, TEST_USER_ID, TEST_DATASET_ID)

    with pytest.raises(InvalidSessionStateError):
        _ = asyncio.run(dialog.confirm_task(None, session.dialog_id, TEST_USER_ID))


def test_confirm_requires_task_in_history(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Подтверждение без тула submit_task в истории отклоняется"""
    dialog, _, sessions = build_service(tmp_path, make_llm, [AIMessage(content="ok")])

    session = dialog.start_dialog_session(None, TEST_USER_ID, TEST_DATASET_ID)
    _ = sessions.update_status(None, session.dialog_id, "awaiting_confirmation")

    with pytest.raises(InvalidSessionStateError, match="не найдена"):
        _ = asyncio.run(dialog.confirm_task(None, session.dialog_id, TEST_USER_ID))


def test_confirm_without_raw_data_rejected(
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Подтверждение для фактов без исходной таблицы отклоняется"""
    datasets = InMemoryDatasetStore()
    datasets.register(
        None,
        DatasetRecord(
            dataset_id="debug",
            owner_id=TEST_USER_ID,
            facts=_prepared_structure_only("debug"),
        ),
    )

    dialog = DialogService(
        messages=InMemoryMessagesStore(),
        dialogs=InMemoryDialogStore(),
        datasets=datasets,
        graphs=CachedGraphBuilder(lambda: make_llm([_SUBMIT_TASK]), 8),
        preparer=prepare_facts_from_raw,
    )

    session = dialog.start_dialog_session(None, TEST_USER_ID, "debug")
    _ = asyncio.run(
        dialog.run_turn(None, session.dialog_id, TEST_USER_ID, "Поставь задачу")
    )

    with pytest.raises(RawDataMissingError):
        _ = asyncio.run(dialog.confirm_task(None, session.dialog_id, TEST_USER_ID))


def test_foreign_user_denied(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Чужая сессия и чужой датасет недоступны"""
    dialog, _, _ = build_service(tmp_path, make_llm, [AIMessage(content="ok")])

    session = dialog.start_dialog_session(None, TEST_USER_ID, TEST_DATASET_ID)

    with pytest.raises(SessionOwnershipError):
        _ = asyncio.run(dialog.run_turn(None, session.dialog_id, 999, "Привет"))

    with pytest.raises(UnknownDatasetError):
        _ = dialog.start_dialog_session(None, 999, TEST_DATASET_ID)


def test_unknown_session_denied(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Ход по несуществующей сессии отклоняется"""
    dialog, _, _ = build_service(tmp_path, make_llm, [AIMessage(content="ok")])

    with pytest.raises(UnknownSessionError):
        _ = asyncio.run(dialog.run_turn(None, "missing", TEST_USER_ID, "Привет"))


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
        has_tuning_data=False,
    )
