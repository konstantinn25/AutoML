"""
Общий конфигуратор AutoGluon: сборка конфигурации из согласованных решений.
Не зависит от AutoGluon и LangGraph; используется server и worker.
"""

from typing import Any

from data_analysis.dataset_tools import ConfigurationProfile

from automl_core.constants import (
    ALLOWED_METRICS,
    DEFAULT_METRICS,
    DEFAULT_NUM_GPUS,
    DEFAULT_TIME_LIMIT,
)
from automl_core.training_request import TrainingRequest


def validate_task_metric(problem_type: str, eval_metric: str | None) -> None:
    """Проверяет совместимость метрики с типом задачи."""
    if problem_type not in ALLOWED_METRICS:
        raise ValueError(f"Тип задачи {problem_type!r} не поддерживается.")

    if eval_metric is None:
        return

    allowed = ALLOWED_METRICS[problem_type]
    if eval_metric not in allowed:
        raise ValueError(
            f"Метрика {eval_metric!r} несовместима с типом задачи {problem_type!r}. "
            f"Допустимые метрики: {', '.join(allowed)}."
        )


def _resolve_label(target: str, profile: ConfigurationProfile) -> str:
    """Сопоставляет таргет запроса с колонкой профиля."""
    if target in profile.columns:
        return target

    label = profile.target_mapping.get(target)
    if label is None:
        raise ValueError(f"Нужно уточнить столбец для цели {target!r}.")

    if label not in profile.columns:
        raise ValueError(f"Целевой столбец {label!r} отсутствует в таблице.")

    return label


def _require_features(
    request: TrainingRequest, profile: ConfigurationProfile, label: str
) -> None:
    """Проверяет обязательные признаки против колонок и исключений профиля."""
    if request.required_features is None:
        return

    for name in request.required_features:
        if name == label:
            raise ValueError(
                f"Целевой столбец {label!r} нельзя использовать как входной признак."
            )

        if name not in profile.columns:
            raise ValueError(f"Обязательный признак {name!r} отсутствует в таблице.")

    blocked = [
        name for name in request.required_features if name in profile.columns_to_exclude
    ]

    if blocked:
        details = [
            f"{name}: {profile.exclusion_reasons.get(name, 'исключён по профилю данных')}"
            for name in blocked
        ]
        raise ValueError("Конфликт обязательных признаков. " + ". ".join(details))


def build_base_config(
    request: TrainingRequest, profile: ConfigurationProfile
) -> dict[str, Any]:
    """Собирает конфигурацию обучения из контракта агента и профиля данных.

    Валидация значений выполняется контрактом; здесь остаются умолчания
    для неуказанных полей и согласование с профилем данных.
    """
    label = _resolve_label(request.target, profile)
    eval_metric = (
        request.eval_metric
        if request.eval_metric is not None
        else DEFAULT_METRICS.get(request.task_type)
    )

    config: dict[str, Any] = {
        "label": label,
        "problem_type": request.task_type,
        "presets": request.presets,
        "time_limit": request.time_limit or DEFAULT_TIME_LIMIT,
        "num_cpus": request.num_cpus if request.num_cpus is not None else "auto",
        "num_gpus": (
            request.num_gpus if request.num_gpus is not None else DEFAULT_NUM_GPUS
        ),
        "validation_procedure": request.validation_procedure or "auto",
        "ignored_columns": list(profile.columns_to_exclude),
    }

    if eval_metric is not None:
        config["eval_metric"] = eval_metric

    if profile.positive_class is not None:
        config["positive_class"] = profile.positive_class

    if request.excluded_model_types is not None:
        config["excluded_model_types"] = request.excluded_model_types

    if request.extra_metrics is not None:
        config["extra_metrics"] = request.extra_metrics

    if request.num_bag_folds is not None:
        config["num_bag_folds"] = request.num_bag_folds

    if request.holdout_frac is not None:
        config["holdout_frac"] = request.holdout_frac

    if request.auto_stack is not None:
        config["auto_stack"] = request.auto_stack

    if request.num_stack_levels is not None:
        config["num_stack_levels"] = request.num_stack_levels

    _require_features(request, profile, label)

    return config


def build_settings(request: TrainingRequest) -> dict[str, Any]:
    """Определяет, какие результаты показывать после обучения."""
    return {
        "return_leaderboard": request.return_leaderboard is not False,
        "return_feature_importance": request.return_feature_importance is not False,
    }
