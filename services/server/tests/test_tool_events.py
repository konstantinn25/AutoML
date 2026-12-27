"""Тесты публикации и разбора событий исполнения тулов."""

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from server.agent.graph import build_graph

from tests.conftest import ScriptedChatModel


def _tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    """Собирает сообщение агента с одним tool-call."""
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


@tool("flaky", description="Тул с управляемым результатом")
def flaky(mode: str) -> str:
    """Падает при mode='error'."""
    if mode == "error":
        raise ValueError("внутренняя проблема")
    return "ok"


def test_stream_publishes_usage_events_in_order() -> None:
    """События использования тулов приходят из потока в момент исполнения."""
    llm = ScriptedChatModel(
        responses=[
            _tool_call("flaky", {"mode": "ok"}, "call_1"),
            _tool_call("flaky", {"mode": "error"}, "call_2"),
            AIMessage(content="Готово"),
        ]
    )

    graph = build_graph(llm=llm, max_iterations=8, tools=[flaky])

    events = list(
        graph.stream(
            {"messages": [HumanMessage(content="Сделай")], "iterations": 0},
            stream_mode="custom",
        )
    )

    assert events == [
        {"type": "tool_usage", "name": "flaky", "status": "ok", "error": None},
        {
            "type": "tool_usage",
            "name": "flaky",
            "status": "error",
            "error": "Ошибка конфигурации: внутренняя проблема",
        },
    ]
