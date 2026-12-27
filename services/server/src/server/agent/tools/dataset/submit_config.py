"""Тул submit_config: передача согласованных параметров worker."""

from typing import Any

from automl_core.facts import DatasetFacts
from automl_core.training_request import TrainingRequest
from automl_core.worker_payload import WorkerPayload, build_worker_payload
from langchain_core.tools import BaseTool, tool


def make_submit_config_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул конфигурации; полный payload перехватывает tool_node в артефакт."""

    @tool(
        "submit_config",
        description=("Передать готовые параметры конфигурации для AutoGluon."),
        args_schema=TrainingRequest,
    )
    def submit_config(**kwargs: Any) -> WorkerPayload:
        """Строит и проверяет payload; обучение не запускается."""
        return build_worker_payload(facts, TrainingRequest.model_validate(kwargs))

    return submit_config
