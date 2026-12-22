"""Вызов модели с ограниченным контекстом."""

from collections.abc import Callable, Sequence
from typing import Any, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from server.agent.context import (
    ContextTooLarge,
    bounded_history,
    submitted_group_projection,
)
from server.agent.prompts import SYSTEM_PROMPT
from server.agent.state import AgentState
from server.agent.tools import INTERRUPTING_TOOLS

ToolSelector = Callable[[AgentState], Sequence[BaseTool]]


class AgentNode(Protocol):
    """Интерфейс узла графа."""

    def __call__(self, state: AgentState) -> dict[str, Any]: ...


def make_agent_node(
    llm: BaseChatModel,
    max_iterations: int,
    tools: ToolSelector,
    max_context_bytes: int = 48000,
) -> AgentNode:
    """Создаёт узел; схемы не зависят от количества колонок."""

    def agent_node(state: AgentState) -> dict[str, Any]:
        if state["iterations"] >= max_iterations:
            return {
                "messages": [
                    AIMessage(
                        content="Достигнут лимит итераций агента; выполнение прервано."
                    )
                ]
            }
        active_tools = list(tools(state))
        schemas = [convert_to_openai_tool(tool) for tool in active_tools]
        # Служебная инструкция не включает профиль, сырые строки и полный config.
        system = SYSTEM_PROMPT
        try:
            history, _, _ = bounded_history(
                submitted_group_projection(state["messages"]),
                system=system,
                schemas=schemas,
                max_bytes=max_context_bytes,
            )
        except ContextTooLarge:
            return {
                "messages": [
                    AIMessage(
                        content="Запрос превышает бюджет контекста. Сократи запрос или начни новую сессию."
                    )
                ]
            }
        clean = []
        for message in history:
            updates: dict[str, Any] = {"additional_kwargs": {}, "response_metadata": {}}
            if isinstance(message, ToolMessage):
                updates["artifact"] = None
            clean.append(message.model_copy(update=updates))
        response = llm.bind_tools(active_tools).invoke(
            [SystemMessage(content=system), *clean]
        )
        if isinstance(response, AIMessage):
            # ask_user прерывает ход: оставляем ровно тот call, на который придёт ответ.
            interrupt = next(
                (
                    call
                    for call in response.tool_calls
                    if call["name"] in INTERRUPTING_TOOLS
                ),
                None,
            )
            if interrupt is not None:
                response = response.model_copy(
                    update={
                        "content": "",
                        "tool_calls": [interrupt],
                        "additional_kwargs": {},
                        "invalid_tool_calls": [],
                    }
                )
        return {"messages": [response], "iterations": state["iterations"] + 1}

    return agent_node
