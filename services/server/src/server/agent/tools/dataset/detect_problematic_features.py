"""Тул detect_problematic_features: предупреждения качества train."""

from typing import Literal

from automl_core.facts import DatasetFacts, issues
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from server.agent.tools.dataset._serialization import to_json


class ProblematicFeaturesArgs(BaseModel):
    """Фильтры по коду, колонке и серьёзности предупреждений."""

    model_config = ConfigDict(extra="forbid")

    code: str | None = Field(default=None, max_length=64)
    column: str | None = None
    severity: Literal["info", "warning", "critical"] | None = None


def make_detect_problematic_features_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул качества для одной привязанной версии датасета."""

    @tool(
        "detect_problematic_features",
        description="Предупреждения качества train с фильтрами.",
        args_schema=ProblematicFeaturesArgs,
    )
    def detect_problematic_features(
        code: str | None = None,
        column: str | None = None,
        severity: Literal["info", "warning", "critical"] | None = None,
    ) -> str:
        """Возвращает отфильтрованные сохранённые предупреждения качества."""
        return to_json(
            issues(facts, source="quality", code=code, column=column, severity=severity)
        )

    return detect_problematic_features
