"""Проверка загрузки модели, входной схемы и ответа одной строки."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from autogluon.tabular import TabularPredictor
from automl_db.models import Model
from automl_db.schemas import ForwardRequest, PredictionResult
from worker.prediction import PredictionError, predict_one
from worker.prediction_frame import FeatureValueError
from worker.split_storage import describe_columns


@pytest.fixture
def model() -> Model:
    """Метаданные опубликованной модели."""
    return Model(
        id=7,
        training_job_id=12,
        model_path="models/12/predictor",
        feature_schema=[{"name": "x", "dtype": "int64"}],
    )


@pytest.fixture
def predictor(tmp_path: Path, model: Model, monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Модель с изменённым порогом бинарного решения."""
    (tmp_path / model.model_path).mkdir(parents=True)
    fitted = Mock(problem_type="binary", label="y", class_labels=["no", "yes"])
    fitted.features.return_value = ["x"]
    fitted.predict.return_value = pd.Series(["yes"])
    fitted.predict_proba.return_value = pd.DataFrame(
        [[0.6, 0.4]], columns=fitted.class_labels
    )
    monkeypatch.setattr(TabularPredictor, "load", Mock(return_value=fitted))
    return fitted


def _request(proba: bool = False) -> ForwardRequest:
    return ForwardRequest(model_id=7, features={"x": 3}, return_probabilities=proba)


def test_threshold(tmp_path: Path, model: Model, predictor: Mock) -> None:
    """Метка берётся из predict, даже если порог отличается от 0.5."""
    result = predict_one(tmp_path, model, _request(True))
    predictor.predict.assert_called_once()
    assert result.prediction == "yes"
    assert result.probabilities and [p.label for p in result.probabilities] == [
        "no",
        "yes",
    ]
    assert result.probabilities[1].probability == pytest.approx(0.4)


def test_no_probabilities(tmp_path: Path, model: Model, predictor: Mock) -> None:
    """По умолчанию второй вызов модели не нужен."""
    assert predict_one(tmp_path, model, _request()).probabilities is None
    predictor.predict_proba.assert_not_called()


def test_regression_request(tmp_path: Path, model: Model, predictor: Mock) -> None:
    """Запрос распределения для регрессии отклоняется до predict."""
    predictor.problem_type = "regression"
    with pytest.raises(FeatureValueError, match="регрессии"):
        predict_one(tmp_path, model, _request(True))
    predictor.predict.assert_not_called()


@pytest.mark.parametrize(
    "key", ["../other", "models/1/predictor", "/tmp/model", "models/12/predictor"]
)
def test_invalid_location(
    tmp_path: Path, model: Model, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Отсутствующие и посторонние каталоги не загружаются."""
    model.model_path = key
    load = Mock()
    monkeypatch.setattr(TabularPredictor, "load", load)
    with pytest.raises(PredictionError):
        predict_one(tmp_path, model, _request())
    load.assert_not_called()


def test_link(tmp_path: Path, model: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    """Перенаправление на другой каталог внутри тома отклоняется."""
    path = tmp_path / model.model_path
    path.parent.mkdir(parents=True)
    path.symlink_to(tmp_path, target_is_directory=True)
    load = Mock()
    monkeypatch.setattr(TabularPredictor, "load", load)
    with pytest.raises(PredictionError):
        predict_one(tmp_path, model, _request())
    load.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        "load",
        "predict",
        "empty",
        "many",
        "nan",
        "schema",
        "unknown",
        "labels",
        "sum",
        "missing",
        "invalid",
        "kind",
        "text",
        "target",
    ],
)
def test_safe_failure(
    tmp_path: Path,
    model: Model,
    predictor: Mock,
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """В публичном сообщении нет пути или внутренних подробностей."""
    if failure == "load":
        monkeypatch.setattr(
            TabularPredictor, "load", Mock(side_effect=OSError("private"))
        )
    elif failure == "predict":
        predictor.predict.side_effect = RuntimeError("private")
    elif failure == "schema":
        predictor.features.return_value = ["unknown"]
    elif failure == "labels":
        predictor.predict_proba.return_value = pd.DataFrame([[1.0]], columns=["yes"])
    elif failure == "sum":
        predictor.predict_proba.return_value = pd.DataFrame(
            [[0.1, 0.2]], columns=["no", "yes"]
        )
    elif failure == "kind":
        predictor.problem_type = "invalid"
    elif failure == "target":
        predictor.label = "x"
    elif failure == "text":
        predictor.problem_type = "regression"
    else:
        predictor.predict.return_value = pd.Series(
            {
                "empty": [],
                "many": [1, 2],
                "nan": [float("nan")],
                "unknown": ["private"],
                "invalid": [None],
                "missing": [pd.NA],
            }[failure]
        )
    with pytest.raises(PredictionError) as error:
        predict_one(tmp_path, model, _request(failure != "text"))
    assert "private" not in str(error.value)
    assert str(tmp_path) not in str(error.value)


@pytest.mark.parametrize(
    "kind", ["wrong_id", "empty", "corrupt", "dtype", "columns", "value"]
)
def test_input_errors(tmp_path: Path, model: Model, kind: str) -> None:
    """Ошибки схемы отделены от ошибок клиента."""
    if kind == "wrong_id":
        model.id = 8
    elif kind == "corrupt":
        model.feature_schema = [{"name": "x"}]
    elif kind == "empty":
        model.feature_schema = []
    else:
        model.feature_schema = [
            {
                "name": "y" if kind == "columns" else "x",
                "dtype": "bad" if kind == "dtype" else "bool",
            }
        ]
    with pytest.raises(
        FeatureValueError if kind in {"columns", "value"} else PredictionError
    ):
        predict_one(tmp_path, model, _request())


@pytest.mark.integration
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_real_prediction(tmp_path: Path, task: str, model: Model) -> None:
    """Сравнивает новый вызов с прогнозом обученного Predictor до перезагрузки."""
    frame = pd.DataFrame(
        {"x": [i % 13 for i in range(150)], "a": [i % 5 for i in range(150)]}
    )
    if task == "binary":
        frame["y"] = (frame["x"] > 6).astype(int)
    elif task == "multiclass":
        frame["y"] = frame["x"].map(lambda x: ["one", "two", "three"][x % 3])
    else:
        frame["y"] = frame["x"] * 2.5 + frame["a"]
    row = frame[["x", "a"]].iloc[[5]]
    model.feature_schema = [c.model_dump(mode="json") for c in describe_columns(row)]
    fitted = TabularPredictor(
        label="y", problem_type=task, path=str(tmp_path / model.model_path), verbosity=0
    ).fit(
        frame,
        hyperparameters={"RF": {"n_estimators": 10}},
        num_cpus=1,
        num_gpus=0,
        fit_weighted_ensemble=False,
    )
    request = ForwardRequest(
        model_id=7, features={"a": 0, "x": 5}, return_probabilities=task != "regression"
    )
    result = predict_one(tmp_path, model, request)
    assert result.prediction == fitted.predict(row).iloc[0]
    assert PredictionResult.model_validate_json(result.model_dump_json()) == result
    if task != "regression":
        expected = fitted.predict_proba(row).iloc[0]
        assert result.probabilities
        assert [p.label for p in result.probabilities] == list(expected.index)
        assert [p.probability for p in result.probabilities] == pytest.approx(
            expected.tolist()
        )
    else:
        assert result.probabilities is None
