"""Повторное получение уточнений, не вошедших в ограниченную историю LLM."""

import json
from collections.abc import Sequence
from typing import Literal

from automl_core.paging import page
from langchain_core.messages import AnyMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from server.agent.chat import extract_worker_payload
from server.agent.context import user_clarifications


class ClarificationArgs(BaseModel):
    """Поиск исходных сообщений пользователя и ответов на уточнения."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(default="", max_length=256)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=5, ge=1, le=50)


class PreviousConfigArgs(BaseModel):
    """Постраничное чтение последней проверенной конфигурации."""

    model_config = ConfigDict(extra="forbid")
    section: Literal["parameters", "ignored_columns", "settings"] = "parameters"
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=10, ge=1, le=50)


def history_tools(messages: Sequence[AnyMessage]) -> list[BaseTool]:
    """Читает только историю данной сессии, без повторного вызова LLM."""

    def clarifications(query: str = "", offset: int = 0, limit: int = 5) -> str:
        records = user_clarifications(messages, query)
        return json.dumps(
            page(records, offset=offset, limit=limit),
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def previous_config(
        section: str = "parameters", offset: int = 0, limit: int = 10
    ) -> str:
        records: list[str] | list[dict[str, object]]
        payload = extract_worker_payload(list(messages))
        if payload is None:
            return '{"available":false}'
        if section == "ignored_columns":
            records = payload.config.get("ignored_columns", [])
        elif section == "settings":
            records = [
                {"key": key, "value": value} for key, value in payload.settings.items()
            ]
        else:
            records = [
                {"key": key, "value": value}
                for key, value in payload.config.items()
                if key not in {"ignored_columns", "positive_class"}
            ]
            # Не раскрываем необязательно разрешённую метку через историю.
            if "positive_class" in payload.config:
                records.append(
                    {
                        "key": "positive_class",
                        "value": "согласован ранее; уточните при изменении",
                    }
                )
        return json.dumps(
            page(records, offset=offset, limit=limit),
            ensure_ascii=False,
            separators=(",", ":"),
        )

    return [
        StructuredTool.from_function(
            func=clarifications,
            name="get_user_clarifications",
            description="Найти прежние сообщения и ответы пользователя, если они не вошли в контекст.",
            args_schema=ClarificationArgs,
        ),
        StructuredTool.from_function(
            func=previous_config,
            name="get_previous_config",
            description="Прочитать страницы предыдущей проверенной конфигурации текущей сессии.",
            args_schema=PreviousConfigArgs,
        ),
    ]
