"""Тул check_leakage: сохранённые сигналы утечек train."""

from typing import Literal

from automl_core.facts import DatasetFacts, issues
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from server.agent.tools.dataset._serialization import to_json


class LeakageArgs(BaseModel):
    """Фильтры по коду, колонке и серьёзности сигналов."""

    model_config = ConfigDict(extra="forbid")

    code: str | None = Field(default=None, max_length=64)
    column: str | None = None
    severity: Literal["info", "warning", "critical"] | None = None


def make_check_leakage_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул утечек для одной привязанной версии датасета."""

    @tool(
        "check_leakage",
        description="Сигналы утечек train; статистические сигналы не доказательство.",
        args_schema=LeakageArgs,
    )
    def check_leakage(
        code: str | None = None,
        column: str | None = None,
        severity: Literal["info", "warning", "critical"] | None = None,
    ) -> str:
        """Возвращает отфильтрованные сохранённые сигналы утечек."""
        return to_json(
            issues(facts, source="leakage", code=code, column=column, severity=severity)
        )

    return check_leakage
