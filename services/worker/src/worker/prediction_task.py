"""Обработка запроса предсказания через Celery."""

from os import getpid
from typing import Any

from automl_db import training
from automl_db.errors import NotFound
from automl_db.schemas import PredictionFailure, PredictionMessage
from pydantic import ValidationError

from worker.prediction import predict_one
from worker.prediction_frame import FeatureValueError
from worker.resources import process_resources


def execute_prediction(message: object) -> dict[str, Any]:
    """Проверяет доступ до чтения файлов и возвращает только JSON."""
    try:
        job = PredictionMessage.model_validate(message)
    except ValidationError:
        raise ValueError("Недопустимое задание предсказания.") from None
    try:
        factory, root = process_resources(getpid())
        with factory() as db:
            model = training.get_model(db, job.user_id, job.request.model_id)
        result = predict_one(root, model, job.request)
        return result.model_dump(mode="json")
    except NotFound:
        return PredictionFailure(error="not_found").model_dump(mode="json")
    except FeatureValueError:
        return PredictionFailure(error="invalid_features").model_dump(mode="json")
    except Exception:
        raise RuntimeError("Не удалось выполнить предсказание.") from None
