"""Тул get_missingness_pattern: пропуски train из сохранённого профиля."""

from automl_core.facts import DatasetFacts, missingness
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict

from server.agent.tools.dataset._serialization import to_json


class MissingnessArgs(BaseModel):
    """Тул не принимает аргументов; лишние поля запрещены."""

    model_config = ConfigDict(extra="forbid")


def make_get_missingness_pattern_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул пропусков для одной привязанной версии датасета."""

    @tool(
        "get_missingness_pattern",
        description="Колонки с пропусками и пары совместных пропусков train.",
        args_schema=MissingnessArgs,
    )
    def get_missingness_pattern() -> str:
        """Возвращает сохранённые факты о пропусках train."""
        return to_json(missingness(facts))

    return get_missingness_pattern
