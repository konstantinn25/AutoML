"""Юнит-тесты графа агента: финальный ответ, прерывание, цикл тулов, лимит итераций."""

from collections.abc import Callable
from typing import Any

import pytest
from automl_core.worker_payload import WorkerPayload
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from server.agent.graph import build_graph
from server.agent.tools.ask_user import ask_user

from tests.conftest import ScriptedChatModel


@pytest.fixture()
def _noop_tool() -> BaseTool:
    """Тестовый тул без побочных эффектов для проверки цикла agent -> tools -> agent"""

    @tool("noop", description="Тестовая заглушка без побочных эффектов")
    def noop() -> str:
        """Возвращает ok"""
        return "ok"

    return noop


@pytest.fixture()
def _submit_tool() -> BaseTool:
    """Терминальный тул: успешный результат превращается в артефакт payload"""

    @tool("submit_config", description="Передать конфигурацию")
    def submit_config() -> WorkerPayload:
        """Возвращает проверенный payload"""
        return WorkerPayload(
            dataset_id="d1", train_fingerprint="fp", config={}, settings={}
        )

    return submit_config


@pytest.fixture()
def _failing_submit_tool() -> BaseTool:
    """Терминальный тул, который падает: артефакта нет, ход возвращается агенту"""

    @tool("submit_task", description="Передать постановку задачи")
    def submit_task() -> str:
        """Всегда падает"""
        raise ValueError("Неверная постановка задачи")

    return submit_task


def _tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    """Собирает сообщение агента с одним tool-call"""
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def test_final_answer_ends_graph(
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Ответ без tool-calls завершает граф за один шаг агента"""
    graph = build_graph(
        llm=make_llm([AIMessage(content="Готово")]), max_iterations=8, tools=[]
    )

    state = graph.invoke(
        {"messages": [HumanMessage(content="Привет")], "iterations": 0}
    )

    last = state["messages"][-1]

    assert isinstance(last, AIMessage)
    assert last.content == "Готово"
    assert state["iterations"] == 1


def test_ask_user_interrupts_before_tools_node(
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Прерывающий тул завершает граф: tools_node не исполняется"""
    question = _tool_call("ask_user", {"question": "Какой таргет?"}, "call_1")
    graph = build_graph(llm=make_llm([question]), max_iterations=8, tools=[ask_user])

    state = graph.invoke(
        {"messages": [HumanMessage(content="Поставь задачу")], "iterations": 0}
    )

    last = state["messages"][-1]

    assert isinstance(last, AIMessage)
    assert last.tool_calls[0]["name"] == "ask_user"
    assert state["iterations"] == 1
    assert not any(isinstance(message, ToolMessage) for message in state["messages"])


def test_regular_tool_calls_execute_and_return_to_agent(
    _noop_tool: BaseTool,
) -> None:
    """Обычный тул исполняется, результат возвращается агенту как ``ToolMessage``"""
    llm = ScriptedChatModel(
        responses=[_tool_call("noop", {}, "call_1"), AIMessage(content="Готово")]
    )

    graph = build_graph(llm=llm, max_iterations=2, tools=[_noop_tool])

    state = graph.invoke(
        {"messages": [HumanMessage(content="Сделай")], "iterations": 0}
    )

    tool_messages = [
        message for message in state["messages"] if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0].content == "ok"
    assert state["messages"][-1].content == "Готово"
    assert state["iterations"] == 2


def test_successful_terminating_tool_ends_turn(
    _submit_tool: BaseTool,
) -> None:
    """Успешный submit с артефактом завершает ход: второго вызова модели нет"""
    llm = ScriptedChatModel(responses=[_tool_call("submit_config", {}, "call_1")])

    graph = build_graph(llm=llm, max_iterations=8, tools=[_submit_tool])

    state = graph.invoke(
        {"messages": [HumanMessage(content="Собери конфигурацию")], "iterations": 0}
    )

    last = state["messages"][-1]

    assert isinstance(last, ToolMessage)
    assert last.name == "submit_config"
    assert last.artifact is not None
    assert "Конфигурация проверена" in last.content
    # Модель вызвана один раз: резюме после submit не генерируется.
    assert llm._index == 1
    assert state["iterations"] == 1


def test_failed_terminating_tool_returns_to_agent(
    _failing_submit_tool: BaseTool,
) -> None:
    """Ошибка терминального тула (без артефакта) возвращается агенту на исправление"""
    llm = ScriptedChatModel(
        responses=[
            _tool_call("submit_task", {}, "call_1"),
            AIMessage(content="Исправляю постановку"),
        ]
    )

    graph = build_graph(llm=llm, max_iterations=8, tools=[_failing_submit_tool])

    state = graph.invoke(
        {"messages": [HumanMessage(content="Поставь задачу")], "iterations": 0}
    )

    tool_messages = [
        message for message in state["messages"] if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0].artifact is None
    assert "Неверная постановка задачи" in tool_messages[0].content
    assert state["messages"][-1].content == "Исправляю постановку"


def test_mixed_terminating_call_rejected_without_execution(
    _noop_tool: BaseTool,
    _submit_tool: BaseTool,
) -> None:
    """Смешанный шаг с терминальным тулом отклоняется целиком, без исполнения"""
    llm = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "noop", "args": {}, "id": "call_1"},
                    {"name": "submit_config", "args": {}, "id": "call_2"},
                ],
            ),
            AIMessage(content="Повторю submit отдельно"),
        ]
    )

    graph = build_graph(llm=llm, max_iterations=8, tools=[_noop_tool, _submit_tool])

    state = graph.invoke(
        {"messages": [HumanMessage(content="Собери конфигурацию")], "iterations": 0}
    )

    tool_messages = [
        message for message in state["messages"] if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 2
    # Ни один вызов не исполнен: ошибки без артефактов для обоих call.
    assert all(message.artifact is None for message in tool_messages)
    assert all("единственным" in message.content for message in tool_messages)
    assert {message.name for message in tool_messages} == {"noop", "submit_config"}
    assert state["messages"][-1].content == "Повторю submit отдельно"


def test_iteration_limit_stops_loop(_noop_tool: Any) -> None:
    """При исчерпании лимита агент завершает ход сообщением о лимите"""
    llm = ScriptedChatModel(
        responses=[_tool_call("noop", {}, "call_1"), _tool_call("noop", {}, "call_2")]
    )
    graph = build_graph(llm=llm, max_iterations=2, tools=[_noop_tool])

    state = graph.invoke(
        {"messages": [HumanMessage(content="Сделай")], "iterations": 0}
    )

    last = state["messages"][-1]

    assert isinstance(last, AIMessage)
    assert "лимит" in last.content
    assert state["iterations"] == 2


def test_invalid_tool_args_return_error_to_agent(
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> None:
    """Ошибка валидации аргументов тула возвращается агенту, не прерывая граф"""

    @tool("strict", description="Тул с обязательным числовым аргументом")
    def strict(limit: int) -> str:
        """Возвращает ok"""
        _ = limit
        return "ok"

    bad = _tool_call("strict", {"limit": "много"}, "call_1")

    graph = build_graph(
        llm=make_llm([bad, AIMessage(content="Исправляю вызов")]),
        max_iterations=8,
        tools=[strict],
    )

    state = graph.invoke(
        {"messages": [HumanMessage(content="Собери конфигурацию")], "iterations": 0}
    )

    tool_messages = [
        message for message in state["messages"] if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1
    assert "Ошибка аргументов тула" in tool_messages[0].content
    assert state["messages"][-1].content == "Исправляю вызов"


def test_unknown_tool_returns_error_to_agent(_noop_tool: BaseTool) -> None:
    """Вызов незарегистрированного тула возвращается агенту как ошибка"""
    llm = ScriptedChatModel(
        responses=[
            _tool_call("missing_tool", {}, "call_1"),
            AIMessage(content="Понял, такого тула нет"),
        ]
    )

    graph = build_graph(llm=llm, max_iterations=2, tools=[_noop_tool])

    state = graph.invoke(
        {"messages": [HumanMessage(content="Сделай")], "iterations": 0}
    )

    tool_messages = [
        message for message in state["messages"] if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1
    assert "Неизвестный тул" in tool_messages[0].content
    assert state["messages"][-1].content == "Понял, такого тула нет"
