from collections.abc import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from server.agent.agent_node import make_agent_node
from server.agent.router import route_after_agent
from server.agent.state import AgentState
from server.agent.tool_node import make_tool_node
from server.agent.tools import TOOLS
from server.agent.tools.dataset import dataset_tools
from server.agent.tools.history import history_tools
from server.storage.datasets import DatasetStore


def build_graph(
    llm: BaseChatModel,
    max_iterations: int,
    tools: Sequence[BaseTool] = (),
    *,
    datasets: DatasetStore | None = None,
    max_context_bytes: int = 48000,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Собирает и компилирует граф агента"""

    def select_tools(state: AgentState) -> Sequence[BaseTool]:
        if tools:
            return tools
        dataset_id = state.get("dataset_id")
        if dataset_id is None:
            return [*TOOLS, *history_tools(state["messages"])]
        facts = datasets.get(dataset_id) if datasets is not None else None
        if facts is None:
            raise ValueError("Датасет не зарегистрирован")
        return [*dataset_tools(facts), *history_tools(state["messages"])]

    builder: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(
        AgentState
    )

    agent_node = make_agent_node(llm, max_iterations, select_tools, max_context_bytes)

    _ = builder.add_node(node="agent", action=agent_node)
    _ = builder.add_node("tools", make_tool_node(select_tools))

    _ = builder.add_edge(START, "agent")
    _ = builder.add_edge("tools", "agent")

    _ = builder.add_conditional_edges(
        "agent", route_after_agent, {"tools": "tools", "__end__": END}
    )

    return builder.compile()
