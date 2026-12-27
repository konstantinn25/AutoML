"""Контракт POST /forward без внешних сервисов."""

from typing import NamedTuple
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from server.api import forward
from server.api.dependencies import get_db_factory, get_owner
from server.main import create_app

BODY = {"model_id": 15, "features": {"area": 70}}


class Api(NamedTuple):
    """Приложение вместе с подменёнными границами: база, история, брокер, модель."""

    client: TestClient
    factory: MagicMock
    record: MagicMock
    broker: MagicMock
    get_model: MagicMock


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Api:
    """Создаёт приложение с подменёнными владельцем, фабрикой транзакций и брокером."""
    app = create_app()
    factory = MagicMock()
    app.dependency_overrides[get_owner] = lambda: 7
    app.dependency_overrides[get_db_factory] = lambda: factory
    get_model = MagicMock()
    monkeypatch.setattr(forward, "get_model", get_model)
    record = MagicMock()
    monkeypatch.setattr(forward, "record_prediction", record)
    broker = MagicMock()
    monkeypatch.setattr(forward, "create_celery_client", lambda: broker)
    return Api(
        client=TestClient(app),
        factory=factory,
        record=record,
        broker=broker,
        get_model=get_model,
    )


def test_requires_auth() -> None:
    """Без токена прогноз недоступен."""
    assert TestClient(create_app()).post("/forward", json=BODY).status_code == 401


@pytest.mark.parametrize(
    "changes",
    [
        {"model_id": True},
        {"model_id": 0},
        {"model_id": "15"},
        {"features": {}},
        {"features": None},
        {"features": {"area": [1]}},
        {"user_id": 1},
        {"model_path": "other"},
        {"return_probabilities": 1},
    ],
)
def test_bad_request(api: Api, changes: dict[str, object]) -> None:
    """Ошибочный запрос отклоняется до поиска модели и отправки в очередь."""
    assert api.client.post("/forward", json={**BODY, **changes}).status_code == 422
    api.factory.assert_not_called()
    api.get_model.assert_not_called()
    api.broker.send_task.assert_not_called()
    api.record.assert_not_called()


def test_no_queue(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    """Неверные настройки Redis не попадают в ответ и не трогают базу."""
    from server.celery_client import create_celery_client

    monkeypatch.setenv("AUTOML_REDIS_HOST", "secret/host")
    monkeypatch.setattr(forward, "create_celery_client", create_celery_client)
    response = api.client.post("/forward", json=BODY)
    assert response.status_code == 503
    assert "secret" not in response.text
    api.factory.begin.assert_not_called()
    api.record.assert_not_called()


def test_no_broker(api: Api) -> None:
    """При сбое публикации соединение с базой освобождено, а история не меняется."""
    api.broker.send_task.side_effect = ConnectionError("secret")
    response = api.client.post("/forward", json=BODY)
    assert response.status_code == 503
    assert "secret" not in response.text
    api.factory.begin.assert_called_once()
    api.factory.begin.return_value.__exit__.assert_called_once()
    api.record.assert_not_called()


def test_plain_prediction(api: Api) -> None:
    """Ожидание прогноза не удерживает соединение с базой, история пишется после."""

    def reply(**_kwargs: object) -> dict[str, int]:
        api.factory.begin.return_value.__exit__.assert_called_once()
        api.factory.begin.assert_called_once()
        return {"prediction": 245000}

    api.broker.send_task.return_value.get.side_effect = reply
    response = api.client.post("/forward", json=BODY)
    assert response.status_code == 200
    assert response.json() == {"model_id": 15, "prediction": 245000}
    assert api.broker.send_task.call_args.kwargs["kwargs"]["message"]["user_id"] == 7
    api.get_model.assert_called_once()
    assert api.get_model.call_args.args[1:3] == (7, 15)
    api.record.assert_called_once()
    assert api.record.call_args.args[1:3] == (7, 15)
