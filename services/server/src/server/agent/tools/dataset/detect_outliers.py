"""Тул detect_outliers: доли выбросов одного столбца train."""

from automl_core.facts import DatasetFacts, outliers
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from server.agent.tools.dataset._serialization import to_json


class OutliersArgs(BaseModel):
    """Имя столбца указывается точно, как в схеме датасета."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(min_length=1, description="Точное имя столбца")


def make_detect_outliers_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул выбросов для одной привязанной версии датасета."""

    @tool(
        "detect_outliers",
        description="Доли выбросов одного столбца train.",
        args_schema=OutliersArgs,
    )
    def detect_outliers(column: str) -> str:
        """Возвращает сохранённые итоги IQR и z-score без экстремальных значений."""
        return to_json(outliers(facts, column))

    return detect_outliers
