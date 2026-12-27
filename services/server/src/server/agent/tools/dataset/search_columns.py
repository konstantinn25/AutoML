"""Тул search_columns: поиск по схеме с ограничением выдачи."""

from automl_core.facts import DatasetFacts, Role, column_records
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from server.agent.tools.dataset._serialization import to_json

# Единственный тул, размер ответа которого зависит от ширины таблицы.
SEARCH_LIMIT = 100


class SearchArgs(BaseModel):
    """Фильтры поиска; выдача ограничена SEARCH_LIMIT записями."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        default="", max_length=256, description="Подстрока имени столбца"
    )
    role: Role | None = Field(default=None, description="Предполагаемая роль")
    kind: str | None = Field(default=None, max_length=32, description="Тип столбца")


def make_search_columns_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул поиска колонок для одной привязанной версии датасета."""

    @tool(
        "search_columns",
        description="Поиск колонок по имени, роли и типу; не более 100 записей за вызов.",
        args_schema=SearchArgs,
    )
    def search_columns(
        query: str = "", role: Role | None = None, kind: str | None = None
    ) -> str:
        """Возвращает совпавшие колонки с пометкой об усечении."""
        records = column_records(facts, query=query, role=role, kind=kind)
        return to_json(
            {
                "total": len(records),
                "truncated": len(records) > SEARCH_LIMIT,
                "columns": records[:SEARCH_LIMIT],
            }
        )

    return search_columns
