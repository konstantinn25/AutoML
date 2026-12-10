from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.tools import BaseTool

from server.agent.agent_node import AgentNode
from server.agent.state import AgentState


def _execute_call(
    tools_by_name: dict[str, BaseTool],
    call: ToolCall,
) -> ToolMessage:
    """Исполняет один tool-call, превращая ошибку в текст наблюдения"""
    tool = tools_by_name.get(call["name"])

    if tool is None:
        observation = f"Неизвестный тул: {call['name']}"
    else:
        try:
            observation = str(tool.invoke(call["args"]))
        except Exception as error:
            observation = f"Ошибка исполнения тула: {error}"

    return ToolMessage(content=observation, name=call["name"], tool_call_id=call["id"])


def make_tool_node(tools: Sequence[BaseTool]) -> AgentNode:
    """
    Создаёт узел исполнения тулов.

    Результаты возвращаются модели как ``ToolMessage``.
    Ошибка тула (в том числе невалидные аргументы) не прерывает граф,
    а возвращается модели текстом ошибки для исправления.
    """
    tools_by_name = {tool.name: tool for tool in tools}

    def tools_node(state: AgentState) -> dict[str, Any]:
        """Исполняет tool-calls последнего сообщения агента"""
        last = state["messages"][-1]

        if not isinstance(last, AIMessage):
            return {"messages": []}

        results = [_execute_call(tools_by_name, call) for call in last.tool_calls]

        return {"messages": results}

    return tools_node
