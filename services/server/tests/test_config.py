from typing import Any

import pytest
from pydantic import ValidationError
from server.config.config import AutoGluonConfig


def _base_data() -> dict[str, Any]:
    """Валидный минимальный набор полей конфигурации"""
    return {"task_type": "binary", "target": "price"}


def test_minimal_config_applies_defaults() -> None:
    """Необязательные поля получают значения по умолчанию"""
    config = AutoGluonConfig.model_validate(_base_data())

    assert config.task_type == "binary"
    assert config.presets == "medium_quality"
    assert config.eval_metric is None
    assert config.time_limit is None
    assert config.excluded_columns == []


def test_full_config_is_accepted() -> None:
    """Все поля конфигурации заполняются одновременно"""
    config = AutoGluonConfig(
        task_type="regression",
        target="price",
        eval_metric="root_mean_squared_error",
        time_limit=600,
        presets="best_quality",
        excluded_columns=["id", "timestamp"],
    )

    assert config.excluded_columns == ["id", "timestamp"]


@pytest.mark.parametrize("task_type", ["classification", "clustering", ""])
def test_invalid_task_type_rejected(task_type: str) -> None:
    """Недопустимый тип задачи отклоняется схемой"""
    with pytest.raises(ValidationError):
        _ = AutoGluonConfig.model_validate({**_base_data(), "task_type": task_type})


@pytest.mark.parametrize("presets", ["fast", "ultra_quality", ""])
def test_invalid_preset_rejected(presets: str) -> None:
    """Недопустимый пресет отклоняется схемой"""
    with pytest.raises(ValidationError):
        _ = AutoGluonConfig.model_validate({**_base_data(), "presets": presets})


@pytest.mark.parametrize("target", [""])
def test_blank_target_rejected(target: str) -> None:
    """Пустой таргет отклоняется схемой"""
    with pytest.raises(ValidationError):
        _ = AutoGluonConfig.model_validate({**_base_data(), "target": target})


@pytest.mark.parametrize("time_limit", [0, -5])
def test_non_positive_time_limit_rejected(time_limit: int) -> None:
    """Неположительный лимит времени отклоняется схемой"""
    with pytest.raises(ValidationError):
        _ = AutoGluonConfig.model_validate({**_base_data(), "time_limit": time_limit})


def test_json_roundtrip() -> None:
    """Сериализация в JSON и обратно сохраняет конфигурацию"""
    config = AutoGluonConfig(
        task_type="multiclass",
        target="species",
        eval_metric="accuracy",
        time_limit=120,
    )

    restored = AutoGluonConfig.model_validate_json(config.model_dump_json())

    assert restored == config


def test_predictor_kwargs_include_metric_only_when_set() -> None:
    """Метрика попадает в kwargs предсказателя, только если задана"""
    minimal = AutoGluonConfig.model_validate(_base_data())
    full = AutoGluonConfig(task_type="binary", target="price", eval_metric="roc_auc")

    assert minimal.to_predictor_kwargs() == {
        "label": "price",
        "problem_type": "binary",
    }
    assert full.to_predictor_kwargs() == {
        "label": "price",
        "problem_type": "binary",
        "eval_metric": "roc_auc",
    }


def test_fit_kwargs_include_time_limit_only_when_set() -> None:
    """Лимит времени попадает в kwargs fit, только если задан"""
    minimal = AutoGluonConfig.model_validate(_base_data())
    limited = AutoGluonConfig.model_validate({**_base_data(), "time_limit": 300})

    assert minimal.to_fit_kwargs() == {"presets": "medium_quality"}
    assert limited.to_fit_kwargs() == {"presets": "medium_quality", "time_limit": 300}
