"""Маршрутизация переходов графа агента."""

from typing import Literal

from langchain_core.messages import AIMessage, ToolMessage

from server.agent.state import AgentState
from server.agent.tools import INTERRUPTING_TOOLS, TERMINATING_TOOLS


def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
    """
    Маршрутизирует ход после агента.

    Прерывающий тул (вопрос пользователю) или финальный ответ завершают граф,
    обычные tool-calls уходят в узел исполнения тулов.
    """
    last = state["messages"][-1]

    if isinstance(last, AIMessage) and last.tool_calls:
        if any(call["name"] in INTERRUPTING_TOOLS for call in last.tool_calls):
            return "__end__"

        return "tools"

    return "__end__"


def route_after_tools(state: AgentState) -> Literal["agent", "__end__"]:
    """
    Маршрутизирует ход после исполнения тулов.

    Успешный терминальный тул завершает ход сразу.
    Признак успеха - артефакт ``ToolMessage``.
    Ошибка исполнения возвращает управление агенту на исправление.
    После обычных тулов управление возвращается агенту.
    """
    last = state["messages"][-1]

    if (
        isinstance(last, ToolMessage)
        and last.name in TERMINATING_TOOLS
        and last.artifact is not None
    ):
        return "__end__"

    return "agent"
