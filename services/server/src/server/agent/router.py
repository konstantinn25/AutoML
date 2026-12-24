"""Маршрутизация переходов графа агента."""

from typing import Literal

from langchain_core.messages import AIMessage

from server.agent.state import AgentState
from server.agent.tools import INTERRUPTING_TOOLS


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
