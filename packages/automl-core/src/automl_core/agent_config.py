"""Контракт согласованной конфигурации и адаптер к существующему worker."""

from typing import Any, Literal

from data_analysis.dataset_profile import ScalarValue
from data_analysis.dataset_tools import build_configuration_profile
from pydantic import BaseModel, ConfigDict, Field

from automl_core.configuration_builder import (
    build_base_config,
    build_settings,
    validate_task_metric,
)
from automl_core.facts import DatasetFacts, TaskType, train_profile
from automl_core.validation import get_validation_params


class TrainingRequest(BaseModel):
    """Параметры, согласованные в диалоге; отсутствующие поля оставляют defaults worker."""

    model_config = ConfigDict(extra="forbid", strict=True)
    task_type: TaskType
    target: str = Field(min_length=1, description="Подтверждённое имя таргета")
    eval_metric: str | None = None
    time_limit: int | None = Field(default=None, ge=1)
    presets: Literal[
        "best_quality",
        "high_quality",
        "good_quality",
        "medium_quality",
        "optimize_for_deployment",
        "interpretable",
    ] = "medium_quality"
    excluded_columns: list[str] = Field(
        default_factory=list,
        description="Согласованные исключения; не исключать эвристики автоматически",
    )
    positive_class: ScalarValue | None = None
    num_cpus: int | Literal["auto"] | None = None
    num_gpus: int | Literal["auto"] | None = None
    validation_procedure: Literal["auto", "holdout", "bagging"] | None = None
    holdout_frac: float | None = Field(default=None, gt=0, le=0.5)
    num_bag_folds: int | None = Field(default=None, ge=0, le=10)
    auto_stack: bool | None = None
    num_stack_levels: int | None = Field(default=None, ge=0, le=3)
    excluded_model_types: list[str] | None = None
    extra_metrics: list[str] | None = None
    required_features: list[str] | None = None
    return_leaderboard: bool | None = None
    return_feature_importance: bool | None = None


class WorkerPayload(BaseModel):
    """Конфигурация и настройки вывода для worker, хранятся вне контекста LLM."""

    dataset_id: str
    train_fingerprint: str
    config: dict[str, Any]
    settings: dict[str, Any]


def _field(value: Any) -> dict[str, Any]:
    return {"status": "explicit" if value is not None else "unknown", "value": value}


def build_worker_payload(
    facts: DatasetFacts, request: TrainingRequest
) -> WorkerPayload:
    """Использует существующий конфигуратор, а не дублирует его defaults."""
    train = train_profile(facts)
    if request.target != facts.target or request.task_type != facts.problem_type:
        raise ValueError("Таргет или тип задачи не соответствует подготовленному train")
    if not train.fingerprint:
        raise ValueError("Отсутствует отпечаток train")
    profile = build_configuration_profile(
        train,
        label=request.target,
        problem_type=request.task_type,
        balance=facts.balance.as_class_balance() if facts.balance else None,
        positive_class=request.positive_class,
        approved_exclusions=dict.fromkeys(
            request.excluded_columns, "Согласовано в диалоге"
        ),
        issues=facts.leakage,
    )
    values = request.model_dump()
    requirements = {
        name: _field(values[name])
        for name in (
            "validation_procedure",
            "holdout_frac",
            "num_bag_folds",
            "auto_stack",
            "num_stack_levels",
            "excluded_model_types",
            "extra_metrics",
            "required_features",
        )
    }
    requirements.update(
        model_comparison=_field(request.return_leaderboard),
        feature_importance=_field(request.return_feature_importance),
    )
    analysis: dict[str, Any] = {
        "target": _field(request.target),
        "task_type": _field(request.task_type),
        "metric": _field(request.eval_metric),
        "conflicts": [],
        "constraints": {
            "training_time": _field(request.time_limit),
            "cpu_limit": _field(request.num_cpus),
            "num_gpus": _field(request.num_gpus),
        },
        "requirements": requirements,
    }
    # Конфигуратор не поддерживает строку auto для CPU; это штатный default fit.
    if request.num_cpus == "auto":
        analysis["constraints"]["cpu_limit"] = _field(None)
    config = build_base_config(analysis, profile)
    config["presets"] = request.presets
    extra = config.get("extra_metrics", [])
    for metric in extra:
        validate_task_metric(request.task_type, metric)
    if len(set(extra)) != len(extra) or config.get("eval_metric") in extra:
        raise ValueError("Дополнительные метрики повторяются или совпадают с основной")
    # Правила валидации переиспользуются worker, без импорта AutoGluon.
    get_validation_params(config)
    return WorkerPayload(
        dataset_id=facts.dataset_id,
        train_fingerprint=train.fingerprint,
        config=config,
        settings=build_settings(analysis),
    )
