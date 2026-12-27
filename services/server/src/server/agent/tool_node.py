"""Узел исполнения тулов агента."""

from collections.abc import Sequence
from typing import Any, Literal

from automl_core.facts import FactError
from automl_core.task_definition import TaskDefinition
from automl_core.worker_payload import WorkerPayload
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from server.agent.agent_node import AgentNode
from server.agent.state import AgentState
from server.agent.tool_events import emit_tool_usage
from server.agent.tools import TERMINATING_TOOLS


def _execute_call(tools_by_name: dict[str, BaseTool], call: ToolCall) -> ToolMessage:
    """Исполняет вызов тула; модель не получает сырых значений из отказов конфигуратора."""
    tool = tools_by_name.get(call["name"])
    artifact: dict[str, Any] | None = None

    tool_status: Literal["ok", "error"] = "error"
    tool_error: str | None = None

    if tool is None:
        observation = "Неизвестный тул"
    else:
        try:
            result = tool.invoke(call["args"])
        except FactError as error:
            # Текст отказа фактов написан без значений данных и помогает модели.
            tool_error = f"Ошибка исполнения тула: {error}"
            observation = tool_error
        except ValidationError as error:
            tool_error = f"Ошибка аргументов тула: {error}"
            observation = tool_error
        except (ValueError, KeyError) as error:
            tool_error = f"Ошибка конфигурации: {error}"
            observation = tool_error
        except Exception as error:
            tool_error = f"Внутренняя ошибка тула: {error}"
            observation = "Ошибка исполнения тула: внутренняя ошибка."
        else:
            tool_status = "ok"
            if isinstance(result, WorkerPayload):
                # Полный payload сохраняется вне контекста модели.
                artifact = result.model_dump(mode="json")
                observation = (
                    "Конфигурация проверена и сохранена. Обучение ещё не запущено."
                )

                if result.warnings:
                    items = "\n".join(f"- {warning}" for warning in result.warnings)
                    observation += f"\nПредупреждения:\n{items}"
            elif isinstance(result, TaskDefinition):
                # Постановка задачи уходит пользователю на подтверждение.
                # В контексте модели остаётся только статус.
                artifact = result.model_dump(mode="json")
                observation = "Задача проверена и ожидает подтверждения пользователя."
            else:
                observation = str(result)

    # Событие использования уходит в поток графа в момент исполнения.
    # CLI и веб показывают строку живо, без ожидания завершения хода.
    emit_tool_usage(call["name"], tool_status, tool_error)

    return ToolMessage(
        content=observation,
        name=call["name"],
        tool_call_id=call["id"],
        artifact=artifact,
    )


def make_tool_node(tools: Sequence[BaseTool]) -> AgentNode:
    """Исполняет только фиксированный набор тулов сессии."""

    by_name = {tool.name: tool for tool in tools}

    def tools_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Исполняет tool-calls последнего сообщения агента"""
        _ = config

        last = state["messages"][-1]

        if not isinstance(last, AIMessage):
            return {"messages": []}

        calls = list(last.tool_calls)

        # Терминальный тул обязан быть единственным вызовом.
        # Смешанный шаг отклоняется без исполнения.
        if len(calls) > 1 and any(call["name"] in TERMINATING_TOOLS for call in calls):
            return {"messages": _reject_mixed_terminating_calls(calls)}

        return {"messages": [_execute_call(by_name, call) for call in calls]}

    return tools_node


def _reject_mixed_terminating_calls(calls: list[ToolCall]) -> list[ToolMessage]:
    """Отклоняет смешанный шаг целиком: терминальный тул должен быть один."""
    return [
        ToolMessage(
            content=(
                f"Тул {call['name']} завершает ход и должен быть единственным "
                "вызовом в сообщении; повтори его отдельно, без других тулов."
            ),
            name=call["name"],
            tool_call_id=call["id"],
        )
        for call in calls
    ]
