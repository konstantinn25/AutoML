"""Вызов модели с полной историей сессии."""

from collections.abc import Sequence
from typing import Any, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from server.agent.prompts import SYSTEM_PROMPT
from server.agent.state import AgentState
from server.agent.tools import INTERRUPTING_TOOLS


class AgentNode(Protocol):
    """Интерфейс узла графа."""

    def __call__(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]: ...


def make_agent_node(
    llm: BaseChatModel, max_iterations: int, tools: Sequence[BaseTool]
) -> AgentNode:
    """
    Создаёт узел агента.
    Сообщения передаются целиком, артефакты не покидают сервер.
    Тулы фиксируются при создании узла: факты загружены до цикла и не меняются.
    """

    llm_with_tools = llm.bind_tools(list(tools))

    def agent_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Делает один шаг агента: вызов LLM; при исчерпании лимита - завершение"""
        _ = config

        if state["iterations"] >= max_iterations:
            return {
                "messages": [
                    AIMessage(
                        content="Достигнут лимит итераций агента; выполнение прервано."
                    )
                ]
            }

        # Санитизация перед провайдером: артефакты не покидают сервер.
        clean = [
            (
                message.model_copy(update={"artifact": None})
                if isinstance(message, ToolMessage)
                else message
            )
            for message in state["messages"]
        ]

        # config прокидывается в модель, чтобы токены ответа доходили до веб-потока
        response = llm_with_tools.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), *clean], config=config
        )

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
