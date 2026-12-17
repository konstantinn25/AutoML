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


def build_graph(
    llm: BaseChatModel,
    max_iterations: int,
    tools: Sequence[BaseTool] = (),
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Собирает и компилирует граф агента"""

    tools = tools or TOOLS

    builder: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(
        AgentState
    )

    agent_node = make_agent_node(llm, max_iterations, tools)

    _ = builder.add_node(node="agent", action=agent_node)
    _ = builder.add_node("tools", make_tool_node(tools))

    _ = builder.add_edge(START, "agent")
    _ = builder.add_edge("tools", "agent")

    _ = builder.add_conditional_edges(
        "agent", route_after_agent, {"tools": "tools", "__end__": END}
    )

    return builder.compile()
