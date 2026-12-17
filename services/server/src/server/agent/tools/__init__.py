from langchain_core.tools import BaseTool

from server.agent.tools.ask_user import ask_user
from server.agent.tools.submit_config import submit_config

TOOLS: tuple[BaseTool, ...] = (ask_user, submit_config)

TOOLS_BY_NAME: dict[str, BaseTool] = {tool.name: tool for tool in TOOLS}

INTERRUPTING_TOOLS: frozenset[str] = frozenset({ask_user.name})

__all__ = ["INTERRUPTING_TOOLS", "TOOLS", "TOOLS_BY_NAME"]
