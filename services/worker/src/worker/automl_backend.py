from autogluon.tabular import TabularDataset, TabularPredictor
from autogluon.tabular.registry import ag_model_registry
from configuration_builder import (
    build_base_config,
    build_settings,
    validate_task_metric,
)
from autogluon.core.utils import infer_eval_metric, infer_problem_type
from autogluon.core.metrics import get_metric


# Проверка настроек внутренней валидации и подготовка аргументов для fit()
def get_validation_params(config, tuning_data=None):
    mode = config.get("validation_procedure", "auto")
    folds = config.get("num_bag_folds")

    if mode not in ("auto", "holdout", "bagging"):
        raise ValueError(f"Неизвестный режим валидации: {mode!r}.")

    if folds is not None:
        if type(folds) is not int or (folds != 0 and not 2 <= folds <= 10):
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

    if auto_stack and folds is None:
        if tuning_data is not None or holdout_frac is not None:
            params["use_bag_holdout"] = True

    return params


# Проверка дополнительных метрик для выбранного типа задачи
def validate_extra_metrics(extra_metrics, problem_type, primary_metric):
    if not isinstance(extra_metrics, list):
        raise ValueError("extra_metrics должен быть списком названий метрик.")

    if extra_metrics and primary_metric is None:
        primary_metric = infer_eval_metric(problem_type).name

    for name in extra_metrics:
        if not isinstance(name, str):
            raise ValueError("Название дополнительной метрики должно быть строкой.")

        validate_task_metric(problem_type, name)

        if name == primary_metric:
            raise ValueError(f"Основная метрика {name!r} уже включена в результат.")

    if len(set(extra_metrics)) != len(extra_metrics):
        raise ValueError("В extra_metrics есть повторяющиеся метрики.")


# Обучение модели AutoGluon по готовой конфигурации
def train_model(train_data, config, tuning_data=None):
    if "time_limit" not in config:
        raise ValueError("В конфигурации отсутствует обязательный параметр time_limit.")

    time_limit = config["time_limit"]
    if type(time_limit) is not int or time_limit <= 0:
        raise ValueError("time_limit должен быть положительным целым числом секунд.")

    problem_type = config.get("problem_type")
    eval_metric = config.get("eval_metric")
    extra_metrics = config.get("extra_metrics", [])

    type_for_validation = problem_type
    if type_for_validation is None and (eval_metric is not None or extra_metrics):
        if isinstance(train_data, str):
            train_data = TabularDataset(train_data)

        label = config["label"]
        if label not in train_data.columns:
            raise ValueError(
                f"Целевой столбец {label!r} отсутствует в обучающих данных."
            )

        type_for_validation = infer_problem_type(train_data[label], silent=True)

    if type_for_validation is not None:
        validate_task_metric(type_for_validation, eval_metric)

    validate_extra_metrics(extra_metrics, type_for_validation, eval_metric)

    fit_params = get_validation_params(config, tuning_data)

    if "excluded_model_types" in config:
        excluded = config["excluded_model_types"]

        if not isinstance(excluded, list):
            raise ValueError("excluded_model_types должен быть списком кодов моделей.")

        for name in excluded:
            if name not in ag_model_registry.keys:
                raise ValueError(f"Неизвестный код семейства моделей: {name!r}.")

        fit_params["excluded_model_types"] = excluded

    predictor = TabularPredictor(
        label=config["label"],
        problem_type=problem_type,
        eval_metric=eval_metric,
        positive_class=config.get("positive_class"),
        learner_kwargs={"ignored_columns": config.get("ignored_columns", [])},
    )

    try:
        predictor.fit(
            train_data=train_data,
            tuning_data=tuning_data,
            presets=config.get("presets", "medium_quality"),
            time_limit=time_limit,
            num_gpus=config.get("num_gpus", "auto"),
            num_cpus=config.get("num_cpus", "auto"),
            **fit_params,
        )
    except Exception as error:
        raise TrainingError(f"Ошибка при обучении AutoGluon: {error}") from error

    return predictor


# Загрузка модели, проверка ее признаков и подсчет метрики на тестовой выборке
def evaluate_model(model_path, test_data, settings, *, expected_config=None):
    predictor = TabularPredictor.load(model_path)

    if expected_config is not None:
        if predictor.label != expected_config["label"]:
            raise ValueError(
                f"Таргет модели — {predictor.label!r}, "
                f"в сценарии указан {expected_config['label']!r}."
            )

        ignored = expected_config.get("ignored_columns", [])
        forbidden = [name for name in predictor.features() if name in ignored]

        if forbidden:
            raise ValueError(
                "Сохранённая модель использует признаки, исключённые в сценарии: "
                + ", ".join(forbidden)
            )

    metric = predictor.eval_metric

    scores = predictor.evaluate(test_data, auxiliary_metrics=False)
    result = {
        "model": predictor.model_best,
        "metric": metric.name,
        "value": metric.convert_score_to_original(scores[metric.name]),
    }

    extra_metrics = (expected_config or {}).get("extra_metrics", [])
    validate_extra_metrics(extra_metrics, predictor.problem_type, metric.name)

    return_leaderboard = settings.get("return_leaderboard", True)
    if return_leaderboard or extra_metrics:
        table = predictor.leaderboard(test_data, extra_metrics=extra_metrics)

        for name in extra_metrics:
            scorer = get_metric(name, predictor.problem_type)
            table[name] = scorer.convert_score_to_original(table[name])

        if extra_metrics:
            best_row = table.loc[table["model"] == result["model"]].iloc[0]
            result["extra_metrics"] = {name: best_row[name] for name in extra_metrics}

        if return_leaderboard:
            result["leaderboard"] = table

    if settings.get("return_feature_importance", True):
        result["feature_importance"] = predictor.feature_importance(
            data=test_data,
            model=predictor.model_best,
            features=predictor.features(),
        )

    return result


# Сборка конфигурации и запуск обучения по разобранному запросу
def train_from_request(train_data, request_analysis, data_profile, tuning_data=None):
    config = build_base_config(request_analysis, data_profile)
    settings = build_settings(request_analysis)
    predictor = train_model(train_data, config, tuning_data=tuning_data)
    return predictor, config, settings


class TrainingError(RuntimeError):
    """Ошибка во время обучения модели AutoGluon."""
