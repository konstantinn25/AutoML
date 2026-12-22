"""Исполнение инструментов; результат для модели ограничен отдельно от артефакта."""

from typing import Any

from automl_core.agent_config import WorkerPayload
from automl_core.paging import TOOL_BYTES
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from server.agent.agent_node import AgentNode, ToolSelector
from server.agent.state import AgentState


def _execute_call(
    tools_by_name: dict[str, BaseTool], call: ToolCall, *, dataset_bound: bool = False
) -> ToolMessage:
    """Исполняет вызов и ограничивает размер наблюдения до передачи в LLM."""
    tool = tools_by_name.get(call["name"])
    artifact: dict[str, Any] | None = None
    if tool is None:
        observation = "Неизвестный тул"
    else:
        try:
            observation = str(tool.invoke(call["args"]))
            if dataset_bound and call["name"] == "submit_config":
                payload = WorkerPayload.model_validate_json(observation)
                artifact = payload.model_dump(mode="json")
                observation = "Конфигурация проверена и сохранена для worker. Обучение ещё не запущено."
        except ValidationError:
            observation = "Ошибка исполнения тула: проверьте аргументы по схеме."
        except (ValueError, KeyError) as error:
            # Тексты ошибок могут включать исходные значения и имена колонок.
            # Полные исключения не отправляются внешнему LLM.
            if dataset_bound:
                observation = "Ошибка исполнения тула: аргументы не согласуются с сохранёнными фактами или правилами конфигурации. Уточните параметры."
            else:
                observation = f"Ошибка исполнения тула: {error}"
        except Exception:
            observation = "Ошибка исполнения тула: внутренняя ошибка."
    if len(observation.encode()) > TOOL_BYTES:
        observation = (
            "Результат превышает лимит выдачи. Уменьшите limit или уточните запрос."
        )
    return ToolMessage(
        content=observation,
        name=call["name"],
        tool_call_id=call["id"],
        artifact=artifact,
    )


def make_tool_node(tools: ToolSelector) -> AgentNode:
    """Исполняет только инструменты, доступные текущей сессии."""

    def tools_node(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return {"messages": []}
        by_name = {tool.name: tool for tool in tools(state)}
        return {
            "messages": [
                _execute_call(
                    by_name, call, dataset_bound=bool(state.get("dataset_id"))
                )
                for call in last.tool_calls
            ]
        }

    return tools_node
