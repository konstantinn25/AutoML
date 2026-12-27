"""Контракт параметров, согласованных в диалоге и используемых при создании WorkerPayload."""

from typing import Annotated, Literal

from data_analysis.dataset_profile import ScalarValue
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from automl_core.constants import (
    ALLOWED_METRICS,
    DEFAULT_METRICS,
    SUPPORTED_MODEL_TYPES,
)
from automl_core.facts import TaskType

CpuCount = Annotated[int, Field(ge=1)]
GpuCount = Annotated[int, Field(ge=0)]


class TrainingRequest(BaseModel):
    """Параметры, согласованные в диалоге; отсутствующие поля оставляют defaults для worker."""

    model_config = ConfigDict(extra="forbid", strict=True)
    task_type: TaskType
    target: str = Field(min_length=1, description="Подтверждённое имя таргета")
    eval_metric: str | None = Field(
        default=None,
        description="Метрика качества; None оставляет выбор worker по типу задачи",
    )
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
    num_cpus: CpuCount | Literal["auto"] | None = Field(
        default=None,
        description="Число ядер CPU (не меньше 1), 'auto' или None для умолчания fit",
    )
    num_gpus: GpuCount | Literal["auto"] | None = Field(
        default=None,
        description="Число GPU (0 и больше), 'auto' или None для умолчания fit",
    )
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

    @field_validator("excluded_model_types")
    @classmethod
    def validate_excluded_model_types(cls, value: list[str] | None) -> list[str] | None:
        """Проверяет коды исключаемых семейств моделей AutoGluon."""

        if value is None:
            return None

        unknown = set(value) - SUPPORTED_MODEL_TYPES

        if unknown:
            raise ValueError(
                "Неизвестные коды семейств моделей: " + ", ".join(sorted(unknown))
            )

        return value

    @model_validator(mode="after")
    def validate_metrics(self) -> "TrainingRequest":
        """Проверяет совместимость метрик с типом задачи и отсутствие повторов."""
        allowed = ALLOWED_METRICS[self.task_type]

        for name, metric in (
            ("Основная", self.eval_metric),
            *(("Дополнительная", metric) for metric in self.extra_metrics or []),
        ):
            if metric is not None and metric not in allowed:
                raise ValueError(
                    f"{name} метрика {metric!r} несовместима с типом задачи "
                    f"{self.task_type!r}. Допустимые метрики: {', '.join(allowed)}."
                )

        if self.extra_metrics is not None and len(set(self.extra_metrics)) != len(
            self.extra_metrics
        ):
            raise ValueError("Дополнительные метрики повторяются.")

        # Для регрессии AutoGluon выбирает RMSE, если метрика не задана.
        primary = (
            self.eval_metric
            if self.eval_metric is not None
            else DEFAULT_METRICS.get(self.task_type, "root_mean_squared_error")
        )
        if primary in (self.extra_metrics or []):
            raise ValueError("Основная метрика повторяется в дополнительных метриках.")

        return self
