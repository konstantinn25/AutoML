from typing import Any, Literal

from pydantic import BaseModel, Field

TaskType = Literal["binary", "multiclass", "regression"]

Preset = Literal[
    "best_quality",
    "high_quality",
    "good_quality",
    "medium_quality",
    "optimize_for_deployment",
    "interpretable",
]


class AutoGluonConfig(BaseModel):
    """Конфигурация обучения AutoGluon"""

    task_type: TaskType = Field(
        description=(
            "Тип ML-задачи: binary - бинарная классификация, "
            "multiclass - многоклассовая классификация, regression - регрессия"
        ),
    )
    target: str = Field(
        min_length=1,
        description="Имя колонки-таргета в датасете",
    )
    eval_metric: str | None = Field(
        default=None,
        description=(
            "Метрика качества AutoGluon (например accuracy, roc_auc, f1, "
            "root_mean_squared_error); None - авто-выбор по типу задачи"
        ),
    )
    time_limit: int | None = Field(
        default=None,
        ge=1,
        description="Лимит времени обучения в секундах; None - без лимита",
    )
    presets: Preset = Field(
        default="medium_quality",
        description=("Пресет качества AutoGluon: от best_quality до interpretable"),
    )
    excluded_columns: list[str] = Field(
        default_factory=list,
        description=(
            "Колонки, исключаемые из признаков (идентификаторы, "
            "пост-фактум признаки и другие утечки)"
        ),
    )

    def to_predictor_kwargs(self) -> dict[str, Any]:
        """Возвращает kwargs конструктора TabularPredictor"""
        kwargs: dict[str, Any] = {
            "label": self.target,
            "problem_type": self.task_type,
        }

        if self.eval_metric is not None:
            kwargs["eval_metric"] = self.eval_metric

        return kwargs

    def to_fit_kwargs(self) -> dict[str, Any]:
        """Возвращает kwargs метода fit TabularPredictor"""
        kwargs: dict[str, Any] = {"presets": self.presets}

        if self.time_limit is not None:
            kwargs["time_limit"] = self.time_limit

        return kwargs
