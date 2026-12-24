"""Тул get_class_balance: распределение классов подтверждённого таргета."""

from automl_core.facts import DatasetFacts, agent_balance
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from server.agent.tools.dataset._serialization import to_json


class BalanceArgs(BaseModel):
    """Таргет должен совпадать с подтверждённым при подготовке train."""

    model_config = ConfigDict(extra="forbid")

    target: str = Field(min_length=1, description="Подтверждённый таргет")


def make_get_class_balance_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул баланса для одной привязанной версии датасета."""

    @tool(
        "get_class_balance",
        description="Баланс подтверждённого таргета train.",
        args_schema=BalanceArgs,
    )
    def get_class_balance(target: str) -> str:
        """Возвращает сохранённое распределение; неразрешённые метки скрыты."""
        return to_json(agent_balance(facts, target))

    return get_class_balance
