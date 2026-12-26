"""Контракт POST /forward без внешних сервисов."""

from unittest.mock import MagicMock

import pytest
from automl_db import training
from fastapi.testclient import TestClient
from server.api import forward
from server.api.database import current_user, get_factory
from server.main import create_app

BODY = {"model_id": 15, "features": {"area": 70}}


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, MagicMock, MagicMock]:
    """Создаёт приложение с отдельными зависимостями запроса."""
    app = create_app()
    factory = MagicMock()
    app.dependency_overrides[current_user] = lambda: 7
    app.dependency_overrides[get_factory] = lambda: factory
    monkeypatch.setattr(training, "get_model", MagicMock())
    broker = MagicMock()
    monkeypatch.setattr(forward, "create_celery_client", lambda: broker)
    return TestClient(app), factory, broker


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
def test_bad_request(
    api: tuple[TestClient, MagicMock, MagicMock], changes: dict[str, object]
) -> None:
    """Ошибочный запрос отклоняется до поиска модели и отправки в очередь."""
    client, factory, broker = api
    assert client.post("/forward", json={**BODY, **changes}).status_code == 422
    factory.assert_not_called()
    broker.send_task.assert_not_called()


def test_no_queue(
    api: tuple[TestClient, MagicMock, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Неверные настройки Redis не попадают в ответ."""
    from server.celery_client import create_celery_client

    client, factory, _ = api
    monkeypatch.setenv("AUTOML_REDIS_HOST", "secret/host")
    monkeypatch.setattr(forward, "create_celery_client", create_celery_client)
    response = client.post("/forward", json=BODY)
    assert response.status_code == 503
    assert "secret" not in response.text
    factory.begin.assert_not_called()


def test_no_broker(api: tuple[TestClient, MagicMock, MagicMock]) -> None:
    """При сбое публикации история не меняется."""
    client, factory, broker = api
    broker.send_task.side_effect = ConnectionError("secret")
    response = client.post("/forward", json=BODY)
    assert response.status_code == 503
    assert "secret" not in response.text
    factory.begin.assert_not_called()


def test_plain_prediction(
    api: tuple[TestClient, MagicMock, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ожидание прогноза не удерживает соединение с базой."""
    from automl_db import history

    client, factory, broker = api
    record = MagicMock()
    monkeypatch.setattr(history, "record_prediction", record)

    def reply(**_kwargs: object) -> dict[str, int]:
        factory.return_value.__exit__.assert_called_once()
        factory.begin.assert_not_called()
        return {"prediction": 245000}

    broker.send_task.return_value.get.side_effect = reply
    response = client.post("/forward", json=BODY)
    assert response.status_code == 200
    assert response.json() == {"model_id": 15, "prediction": 245000}
    assert broker.send_task.call_args.kwargs["kwargs"]["message"]["user_id"] == 7
    record.assert_called_once()
    assert record.call_args.args[1:3] == (7, 15)
