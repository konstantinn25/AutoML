"""Тул get_correlations: сохранённые top-N корреляции train."""

from automl_core.facts import DatasetFacts, correlations
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict

from server.agent.tools.dataset._serialization import to_json


class CorrelationsArgs(BaseModel):
    """Тул не принимает аргументов; лишние поля запрещены."""

    model_config = ConfigDict(extra="forbid")


def make_get_correlations_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул корреляций для одной привязанной версии датасета."""

    @tool(
        "get_correlations",
        description="Сохранённые top-N корреляции train.",
        args_schema=CorrelationsArgs,
    )
    def get_correlations() -> str:
        """Возвращает рассчитанные заранее пары и связи с таргетом."""
        return to_json(correlations(facts))

    return get_correlations
