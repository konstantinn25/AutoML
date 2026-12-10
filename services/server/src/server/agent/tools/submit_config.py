"""Тул передачи финальной конфигурации AutoGluon."""

from langchain_core.tools import tool

from server.config.config import AutoGluonConfig, Preset, TaskType


@tool(
    "submit_config",
    description=(
        "Передать финальную конфигурацию AutoGluon, собранную по итогам диалога. "
        "Вызывай один раз, когда таргет и тип задачи подтверждены пользователем, "
        "а остальные параметры собраны или осознанно оставлены по умолчанию."
    ),
    args_schema=AutoGluonConfig,
)
def submit_config(
    task_type: TaskType,
    target: str,
    eval_metric: str | None = None,
    time_limit: int | None = None,
    presets: Preset = "medium_quality",
    excluded_columns: list[str] | None = None,
) -> str:
    """
    Валидирует конфигурацию схемой и возвращает её JSON.

    В минимальной версии конфигурация не уходит в очередь обучения:
    подтверждённый JSON возвращается агенту как ToolMessage и остаётся в истории.
    """
    config = AutoGluonConfig(
        task_type=task_type,
        target=target,
        eval_metric=eval_metric,
        time_limit=time_limit,
        presets=presets,
        excluded_columns=excluded_columns if excluded_columns is not None else [],
    )

    return config.model_dump_json(indent=2)
