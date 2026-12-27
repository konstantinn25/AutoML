"""Тул get_column_statistics: агрегаты одного столбца train."""

from automl_core.facts import DatasetFacts, statistics
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from server.agent.tools.dataset._serialization import to_json


class StatisticsArgs(BaseModel):
    """Имя столбца указывается точно, как в схеме датасета."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(min_length=1, description="Точное имя столбца")


def make_get_column_statistics_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул статистик для одной привязанной версии датасета."""

    @tool(
        "get_column_statistics",
        description="Агрегаты одного столбца train.",
        args_schema=StatisticsArgs,
    )
    def get_column_statistics(column: str) -> str:
        """Возвращает сохранённые агрегаты без исходных значений."""
        return to_json(statistics(facts, column))

    return get_column_statistics
