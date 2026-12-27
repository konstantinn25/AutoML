"""Проверка настроек внутренней валидации без AutoGluon."""

# Проверка настроек внутренней валидации и подготовка аргументов для fit()
from typing import Any


def get_validation_params(
    config: dict[str, Any], tuning_data: object = None
) -> dict[str, Any]:
    """Проверяет совместимость настроек внутренней валидации."""
    mode = config.get("validation_procedure", "auto")
    folds = config.get("num_bag_folds")

    if mode not in ("auto", "holdout", "bagging"):
        raise ValueError(f"Неизвестный режим валидации: {mode!r}.")

    if folds is not None and (
        type(folds) is not int or (folds != 0 and not 2 <= folds <= 10)
    ):
        raise ValueError(
            "num_bag_folds должен быть равен 0 или целому числу от 2 до 10."
        )

    if mode == "holdout":
        if folds not in (None, 0):
            raise ValueError("Для holdout число фолдов должно быть равно 0.")
        folds = 0

    if mode == "bagging" and folds in (None, 0):
        raise ValueError("Для bagging укажи num_bag_folds от 2 до 10.")

    params = {}
    if folds is not None:
        params["num_bag_folds"] = folds

    if folds and tuning_data is not None:
        params["use_bag_holdout"] = True

    holdout_frac = config.get("holdout_frac")
    if holdout_frac is not None:
        if type(holdout_frac) not in (int, float) or not 0 < holdout_frac <= 0.5:
            raise ValueError(
                "holdout_frac должен быть числом больше 0 и не больше 0.5."
            )

        if tuning_data is not None:
            raise ValueError(
                "Укажи либо holdout_frac, либо готовую выборку tuning_data."
            )

        if folds is not None and folds >= 2:
            raise ValueError(
                "При обычном bagging параметр holdout_frac не используется."
            )

        params["holdout_frac"] = holdout_frac

    auto_stack = config.get("auto_stack", False)
    if not isinstance(auto_stack, bool):
        raise ValueError("auto_stack должен быть равен True или False.")

    levels = config.get("num_stack_levels")
    if levels is not None:
        if type(levels) is not int or not 0 <= levels <= 3:
            raise ValueError("num_stack_levels должен быть целым числом от 0 до 3.")

        if levels > 0 and (folds == 0 or (folds is None and not auto_stack)):
            raise ValueError(
                "Для дополнительных уровней стекинга нужен bagging. "
                "Укажи минимум два фолда или разреши auto_stack без ограничения на фолды."
            )

    params["auto_stack"] = auto_stack

    if folds == 0:
        params["num_stack_levels"] = 0
    elif levels is not None:
        params["num_stack_levels"] = levels

    if (
        auto_stack
        and folds is None
        and (tuning_data is not None or holdout_frac is not None)
    ):
        params["use_bag_holdout"] = True

    return params
