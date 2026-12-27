"""Проверка отправки одной строки и обработки ответов Celery."""

from unittest.mock import Mock

import pytest
from automl_core.training_queue import PREDICTION_TASK
from automl_db.errors import NotFound
from automl_db.schemas import ForwardRequest
from celery import exceptions
from server.prediction_dispatch import (
    InvalidFeatures,
    PredictionTimeout,
    PredictionUnavailable,
    dispatch_prediction,
)


def _request() -> ForwardRequest:
    return ForwardRequest(model_id=3, features={"x": 2})


def test_dispatch() -> None:
    """Сервер отправляет только проверенный ID и запрос, затем удаляет ответ."""
    client = Mock()
    task = client.send_task.return_value
    task.get.return_value = {"prediction": "yes", "probabilities": None}
    result = dispatch_prediction(client, user_id=7, request=_request())
    assert result.prediction == "yes"
    client.send_task.assert_called_once_with(
        PREDICTION_TASK,
        kwargs={
            "message": {"user_id": 7, "request": _request().model_dump(mode="json")}
        },
        kwargsrepr="<скрыто>",
        expires=30,
        retry=False,
    )
    task.get.assert_called_once_with(timeout=30, propagate=False)
    task.forget.assert_called_once()


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ({"error": "not_found"}, NotFound),
        ({"error": "invalid_features"}, InvalidFeatures),
        ({"prediction": None}, PredictionUnavailable),
        ({"error": "private"}, PredictionUnavailable),
        (
            {"prediction": 1, "probabilities": [{"label": 1, "probability": 1.0}]},
            PredictionUnavailable,
        ),
        (RuntimeError("private"), PredictionUnavailable),
    ],
)
def test_bad_reply(reply: object, error: type[Exception]) -> None:
    """Служебные сведения из ответа не попадают в текст ошибки."""
    client = Mock()
    task = client.send_task.return_value
    task.get.return_value = reply
    with pytest.raises(error) as caught:
        dispatch_prediction(client, user_id=7, request=_request())
    assert "private" not in str(caught.value)
    task.forget.assert_called_once()


def test_timeout() -> None:
    """При таймауте нет повторной постановки даже при сбое очистки."""
    client = Mock()
    task = client.send_task.return_value
    task.get.side_effect = exceptions.TimeoutError()
    task.forget.side_effect = RuntimeError()
    with pytest.raises(PredictionTimeout):
        dispatch_prediction(client, user_id=7, request=_request(), timeout=1)
    client.send_task.assert_called_once()


def test_bad_timeout() -> None:
    """Нулевой интервал недопустим."""
    client = Mock()
    with pytest.raises(ValueError):
        dispatch_prediction(client, user_id=7, request=_request(), timeout=0)
    client.send_task.assert_not_called()


def test_broker_error() -> None:
    """Сбой публикации возвращает общую ошибку."""
    client = Mock()
    client.send_task.side_effect = ConnectionError("private")
    with pytest.raises(PredictionUnavailable) as caught:
        dispatch_prediction(client, user_id=7, request=_request())
    assert "private" not in str(caught.value)
