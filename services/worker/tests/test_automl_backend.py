"""Проверка контрактов обучения и оценки без запуска тяжёлых моделей."""

from pathlib import Path
from unittest.mock import MagicMock, Mock

import pandas as pd
import pytest
from autogluon.tabular import TabularPredictor
from automl_db import training
from automl_db.schemas import SplitSpec
from worker import automl_backend as backend
from worker import training_pipeline


@pytest.fixture
def frame() -> pd.DataFrame:
    """Небольшая выборка для бинарной классификации."""
    return pd.DataFrame({"x": range(20), "y": [0, 1] * 10})


@pytest.mark.parametrize(
    ("metrics", "task", "primary", "message"),
    [
        ("r2", "regression", None, "списком"),
        ([1], "binary", "accuracy", "строкой"),
        (["accuracy"], None, "roc_auc", "не поддерживается"),
        (["accuracy"], "binary", "accuracy", "уже включена"),
        (["root_mean_squared_error"], "regression", None, "уже включена"),
        (["r2", "r2"], "regression", None, "повторяющиеся"),
    ],
)
def test_invalid_metrics(
    metrics: object, task: str | None, primary: str | None, message: str
) -> None:
    """Отклоняет неверные метрики, включая повтор автоматически выбранной."""
    with pytest.raises(ValueError, match=message):
        backend.validate_extra_metrics(metrics, task, primary)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "time_limit"),
        ({"time_limit": 0}, "положительным"),
        ({"time_limit": True}, "положительным"),
        ({"time_limit": 10, "excluded_model_types": "GBM"}, "списком"),
        ({"time_limit": 10, "excluded_model_types": ["UNKNOWN"]}, "Неизвестный код"),
        (
            {"time_limit": 10, "label": "missing", "eval_metric": "accuracy"},
            "отсутствует",
        ),
    ],
)
def test_invalid_training_options(
    frame: pd.DataFrame,
    options: dict[str, object],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Останавливает ошибочный запуск до создания Predictor."""
    predictor = Mock()
    monkeypatch.setattr(backend, "TabularPredictor", predictor)
    with pytest.raises(ValueError, match=message):
        backend.train_model(frame, {"label": "y", **options})
    predictor.assert_not_called()


def test_infer_task_from_file(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Проверяет совместимость метрики с типом задачи по данным из файла."""
    reader = Mock(return_value=frame)
    monkeypatch.setattr(backend, "TabularDataset", reader)
    with pytest.raises(ValueError, match="несовместима"):
        backend.train_model(
            "train.csv", {"label": "y", "time_limit": 5, "eval_metric": "r2"}
        )
    reader.assert_called_once_with("train.csv")


def test_fit_failure(frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    """Сохраняет причину ошибки AutoGluon."""
    cause = RuntimeError("fit failed")
    predictor = Mock()
    predictor.return_value.fit.side_effect = cause
    monkeypatch.setattr(backend, "TabularPredictor", predictor)
    with pytest.raises(backend.TrainingError) as caught:
        backend.train_model(frame, {"label": "y", "time_limit": 5})
    assert caught.value.__cause__ is cause


@pytest.mark.parametrize(
    ("label", "message"), [("other", "Таргет"), ("y", "исключённые")]
)
def test_incompatible_model(
    frame: pd.DataFrame, label: str, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Не допускает оценку модели с другим таргетом или исключённым признаком."""
    model = Mock(label=label)
    model.features.return_value = ["x"]
    loader = Mock(return_value=model)
    monkeypatch.setattr(TabularPredictor, "load", loader)
    with pytest.raises(ValueError, match=message):
        backend.evaluate_model(
            "predictor",
            frame,
            {},
            expected_config={"label": "y", "ignored_columns": ["x"]},
        )
    loader.assert_called_once_with("predictor")
    model.evaluate.assert_not_called()


@pytest.mark.parametrize("part", ["train", "validation"])
def test_missing_target(frame: pd.DataFrame, part: str) -> None:
    """Показывает, в какой выборке отсутствует таргет."""
    spec = SplitSpec(
        target="y", problem_type="binary", method="random", split_params={}
    )
    missing = frame.drop(columns="y")
    with pytest.raises(ValueError, match=f"{part}: отсутствует таргет"):
        training_pipeline.validate_targets(
            spec, missing if part == "train" else frame, missing
        )


def test_wrong_predictor_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Модель из чужого каталога нельзя оценивать или публиковать."""
    factory = MagicMock()
    fail, complete, read_test = Mock(), Mock(), Mock()
    monkeypatch.setattr(training, "claim_job", Mock(return_value=True))
    monkeypatch.setattr(training, "fail_job", fail)
    monkeypatch.setattr(training, "complete_job", complete)
    monkeypatch.setattr(
        training_pipeline,
        "load_training_data",
        Mock(return_value=(Mock(), Mock(), None)),
    )
    monkeypatch.setattr(
        training_pipeline,
        "prepare_model_path",
        Mock(return_value=("key", Path("expected").resolve())),
    )
    monkeypatch.setattr(
        training_pipeline,
        "train_model",
        Mock(return_value=Mock(path="wrong")),
    )
    monkeypatch.setattr(training_pipeline, "load_test_frame", read_test)
    with pytest.raises(RuntimeError, match="Каталог сохранённой модели"):
        training_pipeline.run_training_job(factory, Path(), 5)
    fail.assert_called_once()
    assert fail.call_args.args[1] == 5
    read_test.assert_not_called()
    complete.assert_not_called()
