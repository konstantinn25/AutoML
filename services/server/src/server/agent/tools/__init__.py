"""Реестр тулов агента."""

from server.agent.tools.ask_user import ask_user

# Прерывающие тулы: исполнение завершает ход после tools_node и ждёт пользователя.
INTERRUPTING_TOOLS: frozenset[str] = frozenset({ask_user.name})

# Терминальные тулы: успешное исполнение завершает ход после tools_node.
TERMINATING_TOOLS: frozenset[str] = frozenset({"submit_task", "submit_config"})

__all__ = ["INTERRUPTING_TOOLS", "TERMINATING_TOOLS"]
