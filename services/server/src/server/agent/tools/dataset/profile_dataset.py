"""Тул profile_dataset: краткая сводка по датасету без списка колонок."""

from automl_core.facts import DatasetFacts, dataset_summary
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict

from server.agent.tools.dataset._serialization import to_json


class ProfileArgs(BaseModel):
    """Тул не принимает аргументов; лишние поля запрещены."""

    model_config = ConfigDict(extra="forbid")


def make_profile_dataset_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул сводки для одной привязанной версии датасета."""

    @tool(
        "profile_dataset",
        description="Краткая сводка; не содержит списка всех колонок.",
        args_schema=ProfileArgs,
    )
    def profile_dataset() -> str:
        """Возвращает сохранённую сводку структуры и подготовки train."""
        return to_json(dataset_summary(facts))

    return profile_dataset
