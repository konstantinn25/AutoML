"""Проверки контрактов хранилища без подключения к файлам и БД."""

from datetime import UTC, datetime

import pytest
from automl_db.schemas import (
    Column,
    FinishedTraining,
    HistoryQuery,
    Metric,
    Part,
    PredictionResult,
    SplitFiles,
)
from automl_db.session import DatabaseSettings
from pydantic import SecretStr, ValidationError


@pytest.mark.parametrize(
    "key",
    ["../train", "/root/path", "./tmp", "a//file", "C:/file", r"temp\file", "a/../b"],
)
def test_relative_key(key: str) -> None:
    """Абсолютные пути, обход корня и ненормализованные ключи запрещены."""
    with pytest.raises(ValidationError):
        Part(path=key, rows=2)


def test_part_sizes_and_aliasing() -> None:
    """Проверяет пустые выборки и повтор ключей."""
    col = Column(name="target", dtype="int64")
    train = Part(path="a", rows=2)
    with pytest.raises(ValidationError):
        Part(path="b", rows=0)
    with pytest.raises(ValidationError):
        SplitFiles(train=train, test=train, columns=[col])
    with pytest.raises(ValidationError):
        SplitFiles(train=train, test=Part(path="b", rows=1), columns=[col, col])


def test_finite_predictions() -> None:
    """Результаты должны допускать точную передачу в JSON."""
    for x in (False, 0, 1.4, "yes"):
        restored = PredictionResult.model_validate_json(
            PredictionResult(prediction=x).model_dump_json()
        )
        assert type(restored.prediction) is type(x)
    with pytest.raises(ValidationError):
        PredictionResult(prediction=float("nan"))
    with pytest.raises(ValidationError):
        PredictionResult.model_validate(
            {"prediction": "no", "probabilities": [{"label": 1, "probability": 0.2}]}
        )


def test_filters_and_limits() -> None:
    """Отклоняет неверные интервалы и чрезмерный размер страницы."""
    now = datetime.now(UTC)
    for data in (
        {"limit": 101},
        {"offset": -1},
        {"date_to": "2026-01-03T00:00:00"},
        {"date_to": now, "date_from": now},
    ):
        with pytest.raises(ValidationError):
            HistoryQuery.model_validate(data)


def test_metrics_unique() -> None:
    """Нельзя дважды объявить оценку или основную метрику."""
    metric = Metric(
        dataset_part="test", metric_name="f1", metric_value=0.5, is_primary=True
    )
    for second in (metric, metric.model_copy(update={"metric_name": "accuracy"})):
        with pytest.raises(ValidationError):
            FinishedTraining(
                name="model",
                model_path="model",
                feature_schema=[Column(name="x", dtype="int64")],
                metrics=[metric, second],
            )


def test_pg_url() -> None:
    """Выбирается psycopg 3. Посторонний драйвер не допускается."""
    assert (
        DatabaseSettings(database_url=SecretStr("postgresql://localhost/db")).url()
        == "postgresql+psycopg://localhost/db"
    )
    with pytest.raises(ValueError):
        DatabaseSettings(database_url=SecretStr("sqlite:///tmp.db")).url()
