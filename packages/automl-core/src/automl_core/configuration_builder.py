from collections.abc import Callable, Mapping
from typing import Any, Literal

ALLOWED_METRICS = {
    "binary": ("accuracy", "f1", "precision", "recall", "roc_auc", "log_loss"),
    "multiclass": ("accuracy", "f1_macro", "log_loss"),
    "regression": ("root_mean_squared_error", "mean_absolute_error", "r2"),
}

DEFAULT_METRICS = {
    "binary": "roc_auc",
    "multiclass": "f1_macro",
}
DEFAULT_TIME_LIMIT = 600
DEFAULT_NUM_GPUS = 0


# Проверка совместимости метрики с типом задачи
def validate_task_metric(problem_type: str, eval_metric: str | None) -> None:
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


# Чтение числового лимита или перевод текста с единицами измерения в число
def parse_resource_limit(value: object, units: Mapping[str, int]) -> int:
    if type(value) is int and value > 0:
        return value

    if isinstance(value, str):
        text = value.strip().lower()
        text = text.removeprefix("не более ").removeprefix("не больше ")
        number, _, unit = text.partition(" ")

        number_words = {"двух": "2", "пяти": "5"}
        number = number_words.get(number, number)

        if number.isdecimal() and int(number) > 0 and unit in units:
            return int(number) * units[unit]

    raise ValueError(f"Не удалось определить ограничение: {value!r}.")


# Перевод лимита времени обучения в секунды
def parse_time_limit(value: object) -> int:
    units = {
        "секунда": 1,
        "секунду": 1,
        "секунды": 1,
        "секунд": 1,
        "минута": 60,
        "минуту": 60,
        "минуты": 60,
        "минут": 60,
    }
    return parse_resource_limit(value, units)


# Чтение ограничения на число ядер CPU
def parse_num_cpus(value: object) -> int | Literal["auto"]:
    if value == "auto":
        return "auto"

    units = {"ядро cpu": 1, "ядра cpu": 1, "ядер cpu": 1}
    return parse_resource_limit(value, units)


# Чтение числа GPU и распознавание просьбы обучаться без GPU
def parse_num_gpus(value: object) -> int | Literal["auto"]:
    if type(value) is int and value >= 0:
        return value

    if isinstance(value, str):
        text = value.strip().lower()
        if text == "auto":
            return "auto"
        if text in ("gpu не использовать", "не использовать gpu", "без gpu"):
            return 0

    raise ValueError(f"Не удалось определить число GPU: {value!r}.")


# Сборка конфигурации обучения по разбору запроса и профилю данных
def build_base_config(
    request_analysis: dict[str, Any],
    data_profile: dict[str, Any],
) -> dict[str, Any]:
    if request_analysis["conflicts"]:
        raise ValueError(
            "Конфликт в запросе: " + "; ".join(request_analysis["conflicts"])
        )

    target_issue = data_profile.get("target_issue")
    if target_issue:
        raise ValueError(f"Требуется уточнить цель прогноза: {target_issue}")

    config: dict[str, Any] = {}
    fields = {
        "target": "label",
        "task_type": "problem_type",
        "metric": "eval_metric",
    }

    for source_name, config_name in fields.items():
        field = request_analysis[source_name]
        if field["status"] in ("explicit", "inferred") and field["value"] is not None:
            config[config_name] = field["value"]

    target = config.get("label")
    if target is None:
        raise ValueError("Не определён целевой столбец.")

    if target in data_profile["columns"]:
        label = target
    else:
        target_mapping = data_profile.get("target_mapping", {})
        label = target_mapping.get(target)
        if label is None:
            raise ValueError(f"Нужно уточнить столбец для цели {target!r}.")
        if label not in data_profile["columns"]:
            raise ValueError(f"Целевой столбец {label!r} отсутствует в таблице.")

    config["label"] = label

    if request_analysis["task_type"]["status"] == "ambiguous":
        raise ValueError("Нужно уточнить тип задачи.")

    problem_type = config.get("problem_type")
    metric_status = request_analysis["metric"]["status"]

    if metric_status == "ambiguous":
        raise ValueError("Нужно уточнить метрику.")

    if metric_status == "unknown" and problem_type in DEFAULT_METRICS:
        config["eval_metric"] = DEFAULT_METRICS[problem_type]

    if problem_type is not None:
        validate_task_metric(problem_type, config.get("eval_metric"))

    classes = data_profile.get("target_classes")
    if problem_type == "binary" and classes is not None and len(classes) != 2:
        raise ValueError(
            f"Для бинарной задачи нужны два класса. "
            f"В профиле указано {len(classes)}: {classes}."
        )

    positive_class = data_profile.get("positive_class")
    if positive_class is not None:
        if problem_type != "binary":
            raise ValueError(
                "Положительный класс можно задать только для бинарной задачи."
            )

        if classes is None:
            raise ValueError("Для проверки положительного класса нужны классы таргета.")

        if positive_class not in classes:
            raise ValueError(
                f"Положительный класс {positive_class!r} "
                f"не согласуется с классами таргета {classes}."
            )

        config["positive_class"] = positive_class

    constraints = request_analysis.get("constraints", {})

    resource_fields: tuple[
        tuple[str, str, Callable[[object], int | Literal["auto"]]], ...
    ] = (
        ("training_time", "time_limit", parse_time_limit),
        ("cpu_limit", "num_cpus", parse_num_cpus),
        ("num_gpus", "num_gpus", parse_num_gpus),
        ("gpu_usage", "num_gpus", parse_num_gpus),
    )

    for source_name, config_name, parse_value in resource_fields:
        field = constraints.get(source_name)
        if field is None or field["status"] == "unknown":
            continue
        if field["status"] not in ("explicit", "inferred"):
            raise ValueError(f"Требуется уточнить ограничение {source_name}.")

        value = parse_value(field["value"])
        if config_name in config and config[config_name] != value:
            raise ValueError(f"Противоречивые ограничения для {config_name}.")
        config[config_name] = value

    config.setdefault("time_limit", DEFAULT_TIME_LIMIT)
    config.setdefault("num_gpus", DEFAULT_NUM_GPUS)
    config["presets"] = "medium_quality"

    requirements = request_analysis.get("requirements", {})

    for name, question in (
        ("excluded_model_types", "Нужно уточнить, какие семейства моделей исключить."),
        ("extra_metrics", "Нужно уточнить, какие дополнительные метрики рассчитать."),
    ):
        field = requirements.get(name)
        if field is None or field["status"] == "unknown":
            continue

        if field["status"] not in ("explicit", "inferred"):
            raise ValueError(question)

        config[name] = field["value"]

    validation_fields = (
        "validation_procedure",
        "holdout_frac",
        "num_bag_folds",
        "auto_stack",
        "num_stack_levels",
    )

    config["validation_procedure"] = "auto"

    for name in validation_fields:
        field = requirements.get(name)
        if field is None or field["status"] == "unknown":
            continue

        if field["status"] not in ("explicit", "inferred"):
            raise ValueError(f"Требуется уточнить параметр валидации {name}.")

        config[name] = field["value"]

    ignored_columns = data_profile.get("columns_to_exclude", [])
    for column in ignored_columns:
        if column == label:
            raise ValueError(f"Целевой столбец {label!r} нельзя исключить.")
        if column not in data_profile["columns"]:
            raise ValueError(f"Столбец {column!r} отсутствует в таблице.")

    required = requirements.get("required_features")
    if required and required["status"] == "ambiguous":
        raise ValueError("Нужно уточнить список обязательных признаков.")
    if required and required["status"] in ("explicit", "inferred"):
        names = required["value"]
        if not isinstance(names, list) or not all(
            isinstance(name, str) for name in names
        ):
            raise ValueError("Ожидался список названий обязательных признаков.")

        for name in names:
            if name == label:
                raise ValueError(
                    f"Целевой столбец {label!r} нельзя использовать как входной признак."
                )
            if name not in data_profile["columns"]:
                raise ValueError(
                    f"Обязательный признак {name!r} отсутствует в таблице."
                )

        blocked = [name for name in names if name in ignored_columns]
        if blocked:
            reasons = data_profile.get("exclusion_reasons", {})
            details = []
            for name in blocked:
                reason = reasons.get(name, "исключён по профилю данных")
                details.append(f"{name}: {reason}")
            raise ValueError("Конфликт обязательных признаков. " + ". ".join(details))

    config["ignored_columns"] = list(ignored_columns)

    return config


# Определение, какие результаты показывать после обучения
def build_settings(request_analysis: dict[str, Any]) -> dict[str, bool]:
    requirements = request_analysis.get("requirements", {})
    settings: dict[str, bool] = {"return_leaderboard": True}

    report_options = [
        (
            "model_comparison",
            "return_leaderboard",
            "показать сравнение обученных моделей",
            "не показывать сравнение обученных моделей",
        ),
        (
            "feature_importance",
            "return_feature_importance",
            "после обучения показать таблицу важности признаков",
            "не показывать таблицу важности признаков",
        ),
    ]

    for source, option, yes_text, no_text in report_options:
        field = requirements.get(source)
        if field is None or field["status"] == "unknown":
            continue
        if field["status"] not in ("explicit", "inferred"):
            raise ValueError(f"Требуется уточнить настройку {source}.")

        value = field["value"]
        if isinstance(value, bool):
            settings[option] = value
        elif isinstance(value, str) and value.strip().lower() == yes_text:
            settings[option] = True
        elif isinstance(value, str) and value.strip().lower() == no_text:
            settings[option] = False
        else:
            raise ValueError(f"Не удалось определить настройку {source}: {value!r}.")

    return settings
