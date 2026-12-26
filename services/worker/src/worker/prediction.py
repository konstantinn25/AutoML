"""Предсказание для одной строки по опубликованной модели владельца."""

from pathlib import Path

import pandas as pd
from autogluon.tabular import TabularPredictor
from automl_db.models import Model
from automl_db.schemas import (
    Column,
    ForwardRequest,
    InvalidFeatureSchema,
    PredictionResult,
    Probability,
    Scalar,
)

from worker.prediction_frame import (
    FeatureSchemaError,
    FeatureValueError,
    build_prediction_frame,
)
from worker.split_storage import resolve_key


class PredictionError(RuntimeError):
    """Модель недоступна или вернула некорректный результат."""


def _load(root: Path, model: Model) -> TabularPredictor:
    key = f"models/{model.training_job_id}/predictor"
    if model.model_path != key:
        raise PredictionError("Каталог модели не соответствует запуску.")
    try:
        path = resolve_key(root, key)
        if path != root.resolve() / key or not path.is_dir():
            raise ValueError
        return TabularPredictor.load(str(path))
    except Exception:
        raise PredictionError("Не удалось загрузить опубликованную модель.") from None


def _scalar(value: object) -> Scalar:
    if hasattr(value, "item"):
        value = value.item()
    if not isinstance(value, str | int | float | bool):
        raise ValueError
    return value


def _probabilities(
    predictor: TabularPredictor, frame: pd.DataFrame
) -> list[Probability]:
    table = predictor.predict_proba(frame, as_pandas=True, as_multiclass=True)
    if (
        not isinstance(table, pd.DataFrame)
        or len(table) != 1
        or list(table.columns) != list(predictor.class_labels)
    ):
        raise ValueError
    return [
        Probability(label=_scalar(label), probability=float(score))
        for label, score in table.iloc[0].items()
    ]


def predict_one(root: Path, model: Model, request: ForwardRequest) -> PredictionResult:
    """Обрабатывает запись, ранее полученную через get_model для владельца."""
    if model.id != request.model_id:
        raise PredictionError("Номер модели не соответствует запросу.")
    try:
        schema = [Column.model_validate(item) for item in model.feature_schema]
    except (TypeError, ValueError):
        raise PredictionError("Повреждена схема модели.") from None
    try:
        frame = build_prediction_frame(request, schema)
    except (FeatureSchemaError, InvalidFeatureSchema):
        raise PredictionError("Не удалось восстановить типы признаков.") from None
    except ValueError as error:
        raise FeatureValueError(str(error)) from None

    predictor = _load(root, model)
    try:
        if (
            not set(predictor.features()).issubset(frame.columns)
            or predictor.label in frame
        ):
            raise ValueError
        if predictor.problem_type not in {"binary", "multiclass", "regression"}:
            raise ValueError
        if request.return_probabilities and predictor.problem_type == "regression":
            raise FeatureValueError(
                "Для регрессии нельзя запросить вероятности классов."
            )
        output = predictor.predict(frame)
        if not isinstance(output, pd.Series) or len(output) != 1:
            raise ValueError
        prediction = _scalar(output.iloc[0])
        if predictor.problem_type == "regression":
            if type(prediction) not in (int, float):
                raise ValueError
        elif prediction not in predictor.class_labels:
            raise ValueError
        return PredictionResult(
            prediction=prediction,
            probabilities=_probabilities(predictor, frame)
            if request.return_probabilities
            else None,
        )
    except FeatureValueError:
        raise
    except Exception:
        raise PredictionError("Не удалось получить предсказание модели.") from None
