"""Проверка соответствия конфигуратора реестру моделей AutoGluon."""

from autogluon.tabular.registry import ag_model_registry
from automl_core.constants import SUPPORTED_MODEL_TYPES


def test_supported_model_types_match_registry() -> None:
    """Список поддерживаемых моделей соответствует установленной версии AutoGluon."""

    registry = set(ag_model_registry.keys)

    missing = registry - SUPPORTED_MODEL_TYPES
    extra = SUPPORTED_MODEL_TYPES - registry

    assert not missing and not extra, (
        f"Список моделей не соответствует реестру AutoGluon. "
        f"Отсутствуют в конфигураторе: {sorted(missing)}. "
        f"Лишние в конфигураторе: {sorted(extra)}."
    )
