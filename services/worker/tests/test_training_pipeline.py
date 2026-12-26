"""Проверки таргета перед обучением."""

from pathlib import Path

import pandas as pd
import pytest
from automl_core.facts import TaskType
from automl_db import training
from automl_db.schemas import SplitSpec
from worker.training_pipeline import (
    build_training_report,
    prepare_model_path,
    validate_targets,
)


@pytest.mark.parametrize(
    ("task", "train", "tuning", "error"),
    [
        ("binary", [0, 1], None, None),
        ("multiclass", [0, 1, 2], [1, 2], None),
        ("regression", [1, 2], [3], None),
        ("binary", [0, None], None, "пропуски"),
        ("binary", [0, 1], [None], "пропуски"),
        ("binary", [0, 0], None, "ровно два"),
        ("multiclass", [0, 1], None, "минимум три"),
        ("binary", [0, 1], [2], "отсутствующие"),
        ("regression", ["a", "b"], None, "числовой"),
        ("regression", [1, 2], [float("inf")], "бесконечные"),
    ],
)
def test_validate_targets(
    task: TaskType,
    train: list[object],
    tuning: list[object] | None,
    error: str | None,
) -> None:
    """Проверяет допустимые выборки и причины отказа."""
    spec = SplitSpec(target="y", problem_type=task, method="random", split_params={})
    data = pd.DataFrame({"y": train})
    validation = pd.DataFrame({"y": tuning}) if tuning is not None else None
    if error is None:
        validate_targets(spec, data, validation)
    else:
        with pytest.raises(ValueError, match=error):
            validate_targets(spec, data, validation)


def test_prepare_model_path(tmp_path: Path) -> None:
    """Каждый запуск получает отдельный каталог без перезаписи."""
    key, path = prepare_model_path(tmp_path, 7)
    assert key == "models/7/predictor"
    assert path == tmp_path.resolve() / key
    assert path.parent.is_dir()
    assert not path.exists()
    with pytest.raises(FileExistsError):
        prepare_model_path(tmp_path, 7)


@pytest.mark.parametrize("job_id", [0, -1, True])
def test_invalid_job_id(tmp_path: Path, job_id: int) -> None:
    """Некорректный ID не создаёт каталог."""
    with pytest.raises(ValueError):
        prepare_model_path(tmp_path, job_id)
    assert not (tmp_path / "models").exists()


def test_training_report() -> None:
    """Сохраняет названия признаков и заменяет пропуски в таблице на null."""
    table = pd.DataFrame(
        {"importance": [0.25], "stddev": [float("nan")]}, index=["area"]
    )
    report = build_training_report({"feature_importance": table}, ["Предупреждение"])
    assert report == {
        "warnings": ["Предупреждение"],
        "feature_importance": [{"feature": "area", "importance": 0.25, "stddev": None}],
    }


def test_report_without_tables() -> None:
    """Сохраняет предупреждения при отключённых таблицах."""
    assert build_training_report({}, ["Проверить данные"]) == {
        "warnings": ["Проверить данные"]
    }


def test_failure_recording_preserves_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Сбой записи статуса не скрывает исходную ошибку и не раскрывает детали."""
    from unittest.mock import MagicMock, Mock

    from worker import training_pipeline as pipeline

    factory = MagicMock()
    error = ValueError("private input")
    monkeypatch.setattr(training, "claim_job", Mock(return_value=True))
    monkeypatch.setattr(pipeline, "load_training_data", Mock(side_effect=error))
    fail = Mock(side_effect=RuntimeError("private database"))
    monkeypatch.setattr(training, "fail_job", fail)
    with pytest.raises(ValueError) as caught:
        pipeline.run_training_job(factory, Path(), 42)
    assert caught.value is error
    fail.assert_called_once()
    assert (
        fail.call_args.args[2]
        == "Не удалось загрузить или проверить конфигурацию и выборки."
    )
    assert "job_id=42" in caplog.text
    assert "private" not in caplog.text


def test_unclaimed_job_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Повторная доставка не меняет статус чужого запуска."""
    from unittest.mock import MagicMock, Mock

    from worker import training_pipeline as pipeline

    fail = Mock()
    load = Mock()
    monkeypatch.setattr(training, "claim_job", Mock(return_value=False))
    monkeypatch.setattr(training, "fail_job", fail)
    monkeypatch.setattr(pipeline, "load_training_data", load)
    assert pipeline.run_training_job(MagicMock(), Path(), 42) is None
    load.assert_not_called()
    fail.assert_not_called()


def test_classification_errors() -> None:
    """Сопоставление по порядку строк работает и для строковых меток."""
    from worker.training_pipeline import summarize_errors

    result = summarize_errors(
        pd.Series(["a", "b", "c"], index=[8, 9, 10]),
        pd.Series(["a", "c", "c"]),
        regression=False,
    )
    assert result.kind == "classification"
    assert result.incorrect == 1
    assert result.error_rate == pytest.approx(1 / 3)


def test_regression_errors() -> None:
    """Смещение сохраняет знак, процентили считаются по модулю."""
    from worker.training_pipeline import summarize_errors

    result = summarize_errors(
        pd.Series([10, 10, 10]), pd.Series([7, 10, 11]), regression=True
    )
    assert result.kind == "regression"
    assert result.bias == pytest.approx(-2 / 3)
    assert result.median_absolute_error == 1
    assert result.p90_absolute_error == pytest.approx(2.6)


@pytest.mark.parametrize("values", [[1], [1, None]])
def test_incomplete_predictions(values: list[int | None]) -> None:
    """Неполный набор прогнозов отклоняется."""
    from worker.training_pipeline import summarize_errors

    with pytest.raises(ValueError, match="прогноз"):
        summarize_errors(pd.Series([1, 0]), pd.Series(values), regression=False)
