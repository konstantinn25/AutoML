"""Контрактные тесты тула submit_task и двухфазной подготовки фактов."""

from typing import Any

import pytest
from automl_core.facts import DatasetFacts, FactError
from automl_core.task_definition import TaskDefinition
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from server.agent.chat import extract_task_definition
from server.agent.tool_node import make_tool_node
from server.agent.tools.dataset import dataset_tools
from server.agent.tools.dataset.submit_task import make_submit_task_tool

from tests.test_dataset_graph import facts_for_test


def structure_only_facts() -> DatasetFacts:
    """Структурные факты с заведомо пригодным таргетом."""
    facts = facts_for_test()

    return DatasetFacts(dataset_id=facts.dataset_id, structure=facts.structure)


def call_task(facts: DatasetFacts, args: dict[str, Any]) -> Any:
    """Вызывает тул submit_task напрямую."""
    return make_submit_task_tool(facts).invoke(args)


def test_submit_task_returns_confirmed_definition() -> None:
    """Валидная постановка возвращается как контракт вне контекста модели."""
    task = call_task(
        structure_only_facts(),
        {"target": "label", "problem_type": "binary"},
    )

    assert isinstance(task, TaskDefinition)
    assert task.target == "label"
    assert task.problem_type == "binary"


def test_submit_task_rejects_unknown_target() -> None:
    """Несуществующая колонка-таргет отклоняется отказом фактов."""
    with pytest.raises(FactError, match="нет в датасете"):
        call_task(
            structure_only_facts(), {"target": "absent", "problem_type": "binary"}
        )


def test_submit_task_rejects_incompatible_problem_type() -> None:
    """Число классов таргета должно соответствовать типу задачи."""
    facts = structure_only_facts()

    with pytest.raises(FactError):
        call_task(facts, {"target": "label", "problem_type": "multiclass"})

    with pytest.raises(FactError):
        call_task(facts, {"target": "label", "problem_type": "regression"})


def test_submit_task_rejects_prepared_train() -> None:
    """При готовом train постановка задачи бессмысленна."""
    facts = facts_for_test()

    with pytest.raises(FactError):
        call_task(facts, {"target": "label", "problem_type": "binary"})


def test_tool_node_moves_task_definition_to_artifact() -> None:
    """Постановка задачи уходит в артефакт; модель видит только статус."""
    facts = structure_only_facts()
    node = make_tool_node(list(dataset_tools(facts)))
    agent_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "submit_task",
                "args": {"target": "label", "problem_type": "binary"},
                "id": "call_1",
            }
        ],
    )

    message = node({"messages": [agent_message], "iterations": 0}, RunnableConfig())[
        "messages"
    ][0]

    assert isinstance(message, ToolMessage)
    assert message.artifact is not None
    assert message.artifact["target"] == "label"
    assert message.artifact["problem_type"] == "binary"
    assert "ожидает подтверждения" in message.content
    assert "label" not in message.content


def test_extract_task_definition_reads_artifact() -> None:
    """Извлечение постановки задачи из истории; без артефакта - None."""
    message = ToolMessage(
        content="Задача проверена и ожидает подтверждения пользователя.",
        name="submit_task",
        tool_call_id="call_1",
        artifact={"target": "label", "problem_type": "binary"},
    )

    assert extract_task_definition([message]) == TaskDefinition(
        target="label", problem_type="binary"
    )
    assert extract_task_definition([AIMessage(content="ok")]) is None
