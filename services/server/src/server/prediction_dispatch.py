"""Отправка запроса предсказания без импорта AutoGluon."""

from contextlib import suppress

from automl_core.training_queue import PREDICTION_TASK
from automl_db.errors import NotFound
from automl_db.schemas import (
    ForwardRequest,
    PredictionFailure,
    PredictionMessage,
    PredictionResult,
)
from celery import Celery, exceptions
from pydantic import TypeAdapter


class PredictionUnavailable(RuntimeError):
    """Нет подтверждённого ответа исполнителя."""


class PredictionTimeout(PredictionUnavailable):
    """Истекло время ожидания результата."""


class InvalidFeatures(ValueError):
    """Входная строка не подходит выбранной модели."""


_reply = TypeAdapter(PredictionResult | PredictionFailure)


def dispatch_prediction(
    client: Celery, *, user_id: int, request: ForwardRequest, timeout: int = 30
) -> PredictionResult:
    """Отправляет одну строку и проверяет ответ без автоматической повторной отправки."""
    job = PredictionMessage(user_id=user_id, request=request)
    if timeout <= 0:
        raise ValueError("Время ожидания должно быть положительным.")
    try:
        task = client.send_task(
            PREDICTION_TASK,
            kwargs={"message": job.model_dump(mode="json")},
            kwargsrepr="<скрыто>",
            expires=timeout,
            retry=False,
        )
        try:
            raw = task.get(timeout=timeout, propagate=False)
        except exceptions.TimeoutError:
            raise PredictionTimeout("Истекло время ожидания прогноза.") from None
        finally:
            with suppress(Exception):
                task.forget()
        result = _reply.validate_python(raw, strict=True)
    except PredictionTimeout:
        raise
    except Exception:
        raise PredictionUnavailable("Не удалось получить прогноз.") from None
    if isinstance(result, PredictionFailure):
        if result.error == "not_found":
            raise NotFound("Модель не найдена")
        raise InvalidFeatures(
            "Проверьте значения признаков и доступность вероятностей для выбранной модели."
        )
    if request.return_probabilities != (result.probabilities is not None):
        raise PredictionUnavailable("Неверный формат прогноза.")
    return result
