"""Исполнение задания предсказания без внешней инфраструктуры."""

import runpy
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
from automl_core.training_queue import PREDICTION_QUEUE, PREDICTION_TASK, TRAINING_QUEUE
from automl_db import training
from automl_db.errors import NotFound
from automl_db.schemas import PredictionResult
from worker import prediction_task
from worker.prediction_frame import FeatureValueError


def _message() -> dict[str, object]:
    return {"user_id": 7, "request": {"model_id": 3, "features": {"x": 2}}}


def test_registered_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Доступ проверяется до прогноза, сессия закрывается до загрузки файлов."""
    monkeypatch.setenv("AUTOML_REDIS_PASSWORD", "test")
    app = runpy.run_module("worker.celery_app")["app"]
    with app:
        route = app.amqp.router.route({}, PREDICTION_TASK)
        assert route["queue"].name == PREDICTION_QUEUE != TRAINING_QUEUE
        factory = MagicMock()
        monkeypatch.setattr(
            prediction_task, "process_resources", Mock(return_value=(factory, Path()))
        )
        get = Mock()
        monkeypatch.setattr(training, "get_model", get)

        def predict(*args: object) -> PredictionResult:
            factory.return_value.__exit__.assert_called_once()
            assert args[1] is get.return_value
            return PredictionResult(prediction=1)

        monkeypatch.setattr(prediction_task, "predict_one", predict)
        reply = (
            app.tasks[PREDICTION_TASK]
            .apply(kwargs={"message": _message()}, throw=True)
            .get()
        )
        assert reply == {"prediction": 1, "probabilities": None}
        get.assert_called_once_with(factory.return_value.__enter__.return_value, 7, 3)


@pytest.mark.parametrize(
    "changes",
    [{"user_id": True}, {"user_id": 0}, {"model_path": "private"}, {"request": {}}],
)
def test_invalid_message(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, object]
) -> None:
    """Испорченные сообщения отбрасываются без обращения к БД."""
    resources = Mock()
    monkeypatch.setattr(prediction_task, "process_resources", resources)
    with pytest.raises(ValueError, match="Недопустимое"):
        prediction_task.execute_prediction({**_message(), **changes})
    resources.assert_not_called()


def test_missing_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Без доступа к модели вычисление не начинается."""
    monkeypatch.setattr(
        prediction_task, "process_resources", Mock(return_value=(MagicMock(), Path()))
    )
    monkeypatch.setattr(training, "get_model", Mock(side_effect=NotFound("private")))
    predict = Mock()
    monkeypatch.setattr(prediction_task, "predict_one", predict)
    assert prediction_task.execute_prediction(_message()) == {"error": "not_found"}
    predict.assert_not_called()


def test_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Внешние сообщения не содержат исходный текст ошибки."""
    monkeypatch.setattr(
        prediction_task, "process_resources", Mock(return_value=(MagicMock(), Path()))
    )
    monkeypatch.setattr(training, "get_model", Mock())
    predict = Mock(side_effect=FeatureValueError("private"))
    monkeypatch.setattr(prediction_task, "predict_one", predict)
    assert prediction_task.execute_prediction(_message()) == {
        "error": "invalid_features"
    }
    predict.side_effect = OSError("private")
    with pytest.raises(RuntimeError) as caught:
        prediction_task.execute_prediction(_message())
    assert "private" not in str(caught.value)
