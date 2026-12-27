"""Тул get_capabilities: поддерживаемые метрики и настройки worker."""

from automl_core.constants import ALLOWED_METRICS, DEFAULT_NUM_GPUS, DEFAULT_TIME_LIMIT
from automl_core.facts import DatasetFacts
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict

from server.agent.tools.dataset._serialization import to_json


class CapabilitiesArgs(BaseModel):
    """Тул не принимает аргументов; лишние поля запрещены."""

    model_config = ConfigDict(extra="forbid")


def make_get_capabilities_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул возможностей; факты не читаются, параметр един для сборки."""
    _ = facts

    @tool(
        "get_capabilities",
        description="Поддерживаемые метрики и настройки worker.",
        args_schema=CapabilitiesArgs,
    )
    def get_capabilities() -> str:
        """Возвращает допустимые метрики, режимы валидации и значения по умолчанию."""
        return to_json(
            {
                "metrics": ALLOWED_METRICS,
                "validation": ["auto", "holdout", "bagging"],
                "default_time_limit": DEFAULT_TIME_LIMIT,
                "default_num_gpus": DEFAULT_NUM_GPUS,
                "model_codes_checked_by_worker": True,
            }
        )

    return get_capabilities
