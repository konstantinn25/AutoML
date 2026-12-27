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
    DialogOwnershipError,
    InvalidDialogStateError,
    RawDataMissingError,
    UnknownDatasetError,
    UnknownDialogError,
)
from server.service.graphs import CachedGraphBuilder
from server.service.prepare import prepare_facts_from_raw
from server.service.registration import register_raw_dataset
from server.service.worker import WorkerStub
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
) -> tuple[DialogService, InMemoryDatasetStore, InMemoryDialogStore, WorkerStub]:
    """Собирает сервис диалога с одним датасетом из временного CSV."""
    datasets = InMemoryDatasetStore()
    dialogs = InMemoryDialogStore()
    worker = WorkerStub()

    _ = register_raw_dataset(
        datasets,
        write_raw_dataset(tmp_path, dataset_name),
        owner_id=TEST_USER_ID,
    )

    dialog = DialogService(
        messages=InMemoryMessagesStore(),
        dialogs=dialogs,
        datasets=datasets,
        graphs=CachedGraphBuilder(lambda: make_llm(responses), 8),
        preparer=prepare_facts_from_raw,
        worker=worker,
    )

    return dialog, datasets, dialogs, worker


def test_full_two_phase_flow(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Ход с постановкой задачи, подтверждение и ход с полным набором тулов"""
    dialog_service, datasets, _, _ = build_service(
        tmp_path,
        make_llm,
        [_SUBMIT_TASK, AIMessage(content="Конфигурация готова")],
    )

    dialog = dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)
    assert dialog.status == "discussion"

    first: TurnResult = asyncio.run(
        dialog_service.run_turn(None, dialog.dialog_id, TEST_USER_ID, "Поставь задачу")
    )

    assert first.task is not None
    assert first.task.target == "label"
    assert first.tool_events[0].name == "submit_task"

    updated = asyncio.run(
        dialog_service.confirm_task(None, dialog.dialog_id, TEST_USER_ID)
    )
    assert updated.status == "configuring"

    record = datasets.get(None, TEST_DATASET_ID, TEST_USER_ID)
    assert record is not None
    assert record.facts.train is not None

    second: TurnResult = asyncio.run(
        dialog_service.run_turn(None, dialog.dialog_id, TEST_USER_ID, "Продолжай")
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

    record = dialog.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)
    result: TurnResult = asyncio.run(
        dialog.run_turn(
            None,
            record.dialog_id,
            TEST_USER_ID,
            "Поставь задачу",
            on_tool_event=collect,
        )
    )

    assert [event.name for event in received] == ["submit_task"]
    assert [event.name for event in result.tool_events] == ["submit_task"]


def test_start_dialog_is_idempotent(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Повторный старт возвращает ту же сессию пары"""
    dialog_service, _, _, _ = build_service(
        tmp_path, make_llm, [AIMessage(content="ok")]
    )

    first = dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)
    second = dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)

    assert second.dialog_id == first.dialog_id


def test_confirm_requires_awaiting_status(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Подтверждение без постановки задачи отклоняется по фазе сессии"""
    dialog_service, _, _, _ = build_service(
        tmp_path, make_llm, [AIMessage(content="ok")]
    )

    dialog_record = dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)

    with pytest.raises(InvalidDialogStateError):
        _ = asyncio.run(
            dialog_service.confirm_task(None, dialog_record.dialog_id, TEST_USER_ID)
        )


def test_confirm_requires_task_in_history(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Подтверждение без тула submit_task в истории отклоняется"""
    dialog_service, _, dialogs, _ = build_service(
        tmp_path, make_llm, [AIMessage(content="ok")]
    )

    dialog_record = dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)
    _ = dialogs.update_status(None, dialog_record.dialog_id, "awaiting_confirmation")

    with pytest.raises(InvalidDialogStateError, match="не найдена"):
        _ = asyncio.run(
            dialog_service.confirm_task(None, dialog_record.dialog_id, TEST_USER_ID)
        )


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

    dialog_service = DialogService(
        messages=InMemoryMessagesStore(),
        dialogs=InMemoryDialogStore(),
        datasets=datasets,
        graphs=CachedGraphBuilder(lambda: make_llm([_SUBMIT_TASK]), 8),
        preparer=prepare_facts_from_raw,
        worker=WorkerStub(),
    )

    dialog_record = dialog_service.start_dialog(None, TEST_USER_ID, "debug")
    _ = asyncio.run(
        dialog_service.run_turn(
            None, dialog_record.dialog_id, TEST_USER_ID, "Поставь задачу"
        )
    )

    with pytest.raises(RawDataMissingError):
        _ = asyncio.run(
            dialog_service.confirm_task(None, dialog_record.dialog_id, TEST_USER_ID)
        )


def test_foreign_user_denied(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Чужая сессия и чужой датасет недоступны"""
    dialog_service, _, _, _ = build_service(
        tmp_path, make_llm, [AIMessage(content="ok")]
    )

    dialog_record = dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)

    with pytest.raises(DialogOwnershipError):
        _ = asyncio.run(
            dialog_service.run_turn(None, dialog_record.dialog_id, 999, "Привет")
        )

    with pytest.raises(UnknownDatasetError):
        _ = dialog_service.start_dialog(None, 999, TEST_DATASET_ID)


def test_unknown_dialog_denied(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Ход по несуществующей сессии отклоняется"""
    dialog_service, _, _, _ = build_service(
        tmp_path, make_llm, [AIMessage(content="ok")]
    )

    with pytest.raises(UnknownDialogError):
        _ = asyncio.run(
            dialog_service.run_turn(None, "missing", TEST_USER_ID, "Привет")
        )


def test_submit_config_ready_then_launch_sends_payload_to_worker(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """submit_config переводит сессию в config_ready; запуск уходит в worker."""
    dialog_service, datasets, dialogs, worker = build_service(
        tmp_path,
        make_llm,
        [_SUBMIT_TASK, _SUBMIT_CONFIG],
    )

    dialog_record = dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)

    _ = asyncio.run(
        dialog_service.run_turn(
            None, dialog_record.dialog_id, TEST_USER_ID, "Поставь задачу"
        )
    )
    _ = asyncio.run(
        dialog_service.confirm_task(None, dialog_record.dialog_id, TEST_USER_ID)
    )

    result: TurnResult = asyncio.run(
        dialog_service.run_turn(
            None, dialog_record.dialog_id, TEST_USER_ID, "Собери конфигурацию"
        )
    )

    record = dialogs.get(None, dialog_record.dialog_id)

    assert result.config is not None
    assert record is not None
    assert record.status == "config_ready"

    updated = dialog_service.launch_training(
        None, dialog_record.dialog_id, TEST_USER_ID
    )

    assert updated.status == "training"

    launched = worker.get(dialog_record.dialog_id)

    assert launched is not None
    assert launched.dataset_id == TEST_DATASET_ID
    assert launched.train_fingerprint == result.config.train_fingerprint

    stored = datasets.get(None, TEST_DATASET_ID, TEST_USER_ID)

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

    dialog_record = dialog.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)

    with pytest.raises(InvalidDialogStateError, match="Нет конфигурации"):
        _ = dialog.launch_training(None, dialog_record.dialog_id, TEST_USER_ID)

    assert worker.get(dialog_record.dialog_id) is None


def test_launch_requires_config_in_history(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Запуск обучения без тула submit_config в истории отклоняется"""
    dialog_service, _, dialogs, _ = build_service(
        tmp_path,
        make_llm,
        [AIMessage(content="ok")],
    )

    dialog_record = dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)
    _ = dialogs.update_status(None, dialog_record.dialog_id, "config_ready")

    with pytest.raises(InvalidDialogStateError, match="не найдена"):
        _ = dialog_service.launch_training(None, dialog_record.dialog_id, TEST_USER_ID)


def test_config_resubmission_returns_to_config_ready(
    tmp_path: Path,
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """После запуска пользователь может попросить агента обновить конфигурацию."""
    dialog_service, _, dialogs, worker = build_service(
        tmp_path,
        make_llm,
        [_SUBMIT_TASK, _SUBMIT_CONFIG],
    )

    dialog_record = dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)

    _ = asyncio.run(
        dialog_service.run_turn(
            None, dialog_record.dialog_id, TEST_USER_ID, "Поставь задачу"
        )
    )

    _ = asyncio.run(
        dialog_service.confirm_task(None, dialog_record.dialog_id, TEST_USER_ID)
    )

    _ = asyncio.run(
        dialog_service.run_turn(
            None, dialog_record.dialog_id, TEST_USER_ID, "Собери конфигурацию"
        )
    )
    _ = dialog_service.launch_training(None, dialog_record.dialog_id, TEST_USER_ID)

    _ = asyncio.run(
        dialog_service.run_turn(
            None, dialog_record.dialog_id, TEST_USER_ID, "Обнови конфигурацию"
        )
    )

    record = dialogs.get(None, dialog_record.dialog_id)

    assert record is not None
    assert record.status == "config_ready"

    updated = dialog_service.launch_training(
        None, dialog_record.dialog_id, TEST_USER_ID
    )

    assert updated.status == "training"
    assert worker.get(dialog_record.dialog_id) is not None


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
