"""Тесты проверки конфигурации обучения AutoGluon."""

import pandas as pd
import pytest
from automl_core.facts import DatasetFacts, FactError, TaskType, prepare_facts
from automl_core.training_request import TrainingRequest
from automl_core.worker_payload import WorkerPayload, build_worker_payload
from pydantic import ValidationError


@pytest.fixture
def regression_facts() -> DatasetFacts:
    """Профиль обучающей выборки для задачи регрессии."""

    train = pd.DataFrame(
        {
            "area": range(100),
            "rooms": [1, 2, 3, 4] * 25,
            "price": [i * 2500.5 for i in range(100)],
        }
    )

    return prepare_facts(
        "regression_test",
        None,
        train,
        target="price",
        problem_type="regression",
    )


def test_worker_payload_serialization(regression_facts: DatasetFacts) -> None:
    """Конфигурация сохраняет параметры при преобразовании в JSON."""

    request = TrainingRequest(
        task_type="regression",
        target="price",
        eval_metric="mean_absolute_error",
        time_limit=300,
        return_feature_importance=False,
    )

    payload = build_worker_payload(regression_facts, request)
    restored = WorkerPayload.model_validate_json(payload.model_dump_json())

    assert restored == payload
    assert restored.config["label"] == "price"
    assert restored.config["problem_type"] == "regression"
    assert restored.config["time_limit"] == 300
    assert restored.settings["return_feature_importance"] is False


@pytest.mark.parametrize(
    "model_types",
    [
        None,
        [],
        ["GBM", "CAT"],
        ["NN_TORCH", "FASTAI"],
    ],
)
def test_valid_model_types(model_types: list[str] | None) -> None:
    """Поддерживаемые семейства моделей проходят проверку."""

    request = TrainingRequest(
        task_type="regression",
        target="price",
        excluded_model_types=model_types,
    )

    assert request.excluded_model_types == model_types


@pytest.mark.parametrize(
    "model_types",
    [
        ["FAKE_MODEL"],
        ["GBM", "UNKNOWN"],
        ["gbm"],
        ["CATBOOST"],
    ],
)
def test_invalid_model_types(model_types: list[str]) -> None:
    """Неизвестные коды семейств моделей отклоняются."""

    with pytest.raises(ValidationError, match="Неизвестные коды"):
        TrainingRequest(
            task_type="regression",
            target="price",
            excluded_model_types=model_types,
        )


@pytest.mark.parametrize(
    ("task", "metric"),
    [
        ("binary", "roc_auc"),
        ("multiclass", "f1_macro"),
        ("regression", "root_mean_squared_error"),
    ],
)
def test_default_metric_conflict(task: TaskType, metric: str) -> None:
    """Учитывается основная метрика, даже если агент её не передал."""
    with pytest.raises(ValidationError, match="Основная метрика"):
        TrainingRequest(task_type=task, target="label", extra_metrics=[metric])


def test_no_available_features(regression_facts: DatasetFacts) -> None:
    """Обучение невозможно после исключения всех входных признаков."""

    request = TrainingRequest(
        task_type="regression",
        target="price",
        excluded_columns=["area", "rooms"],
    )

    with pytest.raises(FactError, match="не осталось входных признаков"):
        build_worker_payload(regression_facts, request)


def test_combined_feature_exclusion() -> None:
    """Учитываются исключения пользователя и недоступные признаки."""

    train = pd.DataFrame(
        {
            "area": range(100),
            "rooms": [1, 2, 3, 4] * 25,
            "price": [i * 2500.5 for i in range(100)],
        }
    )

    facts = prepare_facts(
        "combined_exclusion",
        None,
        train,
        target="price",
        problem_type="regression",
        feature_availability={"rooms": False},
    )

    request = TrainingRequest(
        task_type="regression",
        target="price",
        excluded_columns=["area"],
    )

    with pytest.raises(FactError, match="не осталось входных признаков"):
        build_worker_payload(facts, request)


@pytest.mark.parametrize(
    ("count", "copy", "excluded", "unknown", "expected"),
    [
        (55, False, [], False, []),
        (99, False, [], False, []),
        (100, False, [], False, ["дисбаланс классов"]),
        (105, False, [], False, ["дисбаланс классов"]),
        (10, True, [], False, ["утечка данных"]),
        (10, True, ["copy"], False, []),
        (100, True, [], False, ["дисбаланс классов", "утечка данных"]),
        (100, True, ["copy"], False, ["дисбаланс классов"]),
        (10, False, [], True, ["Доступность некоторых признаков"]),
    ],
)
def test_configuration_warnings(
    count: int, copy: bool, excluded: list[str], unknown: bool, expected: list[str]
) -> None:
    """Риски оцениваются для оставшихся признаков, порог дисбаланса равен 10:1."""
    target = [0] * count + [1] * 10
    train = pd.DataFrame(
        {"feature": [i % 7 for i in range(len(target))], "target": target}
    )
    if copy:
        train["copy"] = target
    facts = prepare_facts(
        "warnings",
        None,
        train,
        target="target",
        problem_type="binary",
        feature_availability={"feature": None} if unknown else None,
    )
    request = TrainingRequest(
        task_type="binary", target="target", excluded_columns=excluded
    )
    payload = build_worker_payload(facts, request)
    assert len(payload.warnings) == len(expected)
    for fragment in expected:
        assert any(fragment in warning for warning in payload.warnings)
    assert WorkerPayload.model_validate_json(payload.model_dump_json()) == payload


@pytest.mark.parametrize("field", ["config", "settings"])
def test_payload_rejects_non_json(field: str) -> None:
    """Произвольные Python-объекты не попадают в снимок конфигурации."""
    data: dict[str, object] = {
        "dataset_id": "d",
        "train_fingerprint": "a",
        "config": {},
        "settings": {},
    }
    data[field] = {"nested": [object()]}
    with pytest.raises(ValidationError):
        WorkerPayload.model_validate(data)
