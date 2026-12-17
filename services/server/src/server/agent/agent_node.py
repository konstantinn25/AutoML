from collections.abc import Sequence
from typing import Any, Protocol

from langchain.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import BaseTool

from server.agent.prompts import SYSTEM_PROMPT
from server.agent.state import AgentState


class AgentNode(Protocol):
    def __call__(self, state: AgentState) -> dict[str, Any]: ...


def make_agent_node(
    llm: BaseChatModel, max_iterations: int, tools: Sequence[BaseTool]
) -> AgentNode:
    """Создаёт узел вызова LLM с привязанными тулами и защитой от зацикливания"""
    llm_with_tools = llm.bind_tools(list(tools))

    def agent_node(state: AgentState) -> dict[str, Any]:
        """Делает один шаг агента: вызов LLM; при исчерпании лимита - завершение"""
        if state["iterations"] >= max_iterations:
            message = "Достигнут лимит итераций агента; выполнение прервано."

            return {"messages": [AIMessage(content=message)]}

        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = llm_with_tools.invoke(messages)

        return {"messages": [response], "iterations": state["iterations"] + 1}

    return agent_node
