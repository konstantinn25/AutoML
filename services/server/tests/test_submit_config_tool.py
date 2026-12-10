import pytest
from pydantic import ValidationError
from server.agent.tools.submit_config import submit_config
from server.config.config import AutoGluonConfig

_ARGS: dict[str, object] = {
    "task_type": "binary",
    "target": "churn",
    "eval_metric": "roc_auc",
    "time_limit": 300,
    "presets": "good_quality",
    "excluded_columns": ["customer_id"],
}


def test_tool_contract() -> None:
    """Имя и схема аргументов тула зафиксированы контрактом"""
    assert submit_config.name == "submit_config"
    assert submit_config.args_schema is AutoGluonConfig


def test_invoke_returns_validated_config_json() -> None:
    """Тул возвращает JSON валидированной конфигурации"""
    observation = str(submit_config.invoke(dict(_ARGS)))

    config = AutoGluonConfig.model_validate_json(observation)

    assert config.target == "churn"
    assert config.eval_metric == "roc_auc"
    assert config.excluded_columns == ["customer_id"]


def test_invoke_applies_schema_defaults() -> None:
    """Пропущенные поля заполняются значениями по умолчанию схемы"""
    observation = str(
        submit_config.invoke({"task_type": "regression", "target": "price"})
    )

    config = AutoGluonConfig.model_validate_json(observation)

    assert config.presets == "medium_quality"
    assert config.eval_metric is None
    assert config.time_limit is None
    assert config.excluded_columns == []


def test_invoke_is_idempotent() -> None:
    """Повторный вызов с теми же аргументами даёт тот же результат"""
    first = str(submit_config.invoke(dict(_ARGS)))
    second = str(submit_config.invoke(dict(_ARGS)))

    assert first == second


def test_invoke_rejects_invalid_task_type() -> None:
    """Невалидные аргументы отклоняются схемой до исполнения"""
    with pytest.raises(ValidationError):
        submit_config.invoke({**_ARGS, "task_type": "clustering"})
