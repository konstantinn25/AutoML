"""Проверка маршрута статуса без обращения к брокеру и реальной БД."""

from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
from automl_db import training
from automl_db.errors import NotFound
from automl_db.schemas import JobStatus
from fastapi import FastAPI
from fastapi.testclient import TestClient
from server.api.database import current_user, get_session
from server.main import create_app
from sqlalchemy.orm import Session


@pytest.fixture
def api() -> FastAPI:
    """Подменяет только зависимости конкретного приложения."""
    app = create_app()
    app.dependency_overrides[current_user] = lambda: 7
    app.dependency_overrides[get_session] = lambda: Mock(spec=Session)
    return app


@pytest.mark.parametrize("status", ["pending", "running", "completed", "failed"])
def test_status(api: FastAPI, monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    """Номер владельца берётся из зависимости, даже если передан чужой user_id."""
    now = datetime.now(UTC)
    value = JobStatus.model_validate(
        {
            "id": 15,
            "configuration_id": 4,
            "status": status,
            "error_message": "Ошибка обучения" if status == "failed" else None,
            "created_at": now,
            "started_at": None if status == "pending" else now,
            "finished_at": now if status in {"completed", "failed"} else None,
        }
    )
    read = Mock(return_value=value)
    monkeypatch.setattr(training, "get_job", read)
    response = TestClient(api).get("/training/15?user_id=9")
    assert response.status_code == 200
    assert response.json() == value.model_dump(mode="json")
    read.assert_called_once()
    assert read.call_args.args[1:] == (7, 15)


def test_missing_job(api: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    """Отсутствующий или недоступный запуск даёт 404."""
    monkeypatch.setattr(
        training, "get_job", Mock(side_effect=NotFound("Запуск не найден"))
    )
    assert TestClient(api).get("/training/15").status_code == 404


def test_missing_token() -> None:
    """Без токена сервер отклоняет запрос до обращения к базе."""
    assert TestClient(create_app()).get("/training/15").status_code == 401


@pytest.mark.parametrize("value", ["0", "-1", "abc", str(2**63)])
def test_bad_job_id(api: FastAPI, value: str) -> None:
    """Идентификатор должен помещаться в положительный BIGINT."""
    assert TestClient(api).get(f"/training/{value}").status_code == 422


@pytest.mark.parametrize(
    ("body", "key"),
    [
        ({}, "x"),
        ({"configuration_id": True}, "x"),
        ({"configuration_id": "5"}, "x"),
        ({"configuration_id": 0}, "x"),
        ({"configuration_id": 2**63}, "x"),
        ({"configuration_id": 5, "user_id": 9}, "x"),
        ({"configuration_id": 5}, None),
        ({"configuration_id": 5}, "  "),
        ({"configuration_id": 5}, "x" * 129),
    ],
)
def test_bad_start(
    api: FastAPI,
    body: dict[str, object],
    key: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Некорректный запрос отклоняется до создания клиента очереди."""
    from server.api import training as routes
    from server.api.database import get_factory

    api.dependency_overrides[get_factory] = lambda: Mock()
    create = Mock()
    monkeypatch.setattr(routes, "create_celery_client", create)
    headers = {} if key is None else {"Idempotency-Key": key}
    response = TestClient(api).post("/training", json=body, headers=headers)
    assert response.status_code == 422
    create.assert_not_called()


def test_start_requires_auth() -> None:
    """Запуск без JWT отклоняется до обращения к базе."""
    response = TestClient(create_app()).post(
        "/training", json={"configuration_id": 1}, headers={"Idempotency-Key": "start"}
    )
    assert response.status_code == 401


def test_start_unconfigured(api: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ошибки настройки очереди не раскрывают содержимое окружения."""
    from automl_core.training_queue import QueueSettings
    from server.api import training as routes
    from server.api.database import get_factory

    api.dependency_overrides[get_factory] = lambda: Mock()
    monkeypatch.setattr(
        routes, "create_celery_client", lambda: QueueSettings(host="bad/host")
    )
    response = TestClient(api).post(
        "/training", json={"configuration_id": 1}, headers={"Idempotency-Key": "start"}
    )
    assert response.status_code == 503
    assert "bad/host" not in response.text


def test_results_require_auth() -> None:
    """Для отчёта нужен токен."""
    assert TestClient(create_app()).get("/training/1/results").status_code == 401


@pytest.mark.parametrize("value", ["0", "-1", "bad", str(2**63)])
def test_bad_results_id(api: FastAPI, value: str) -> None:
    """Маршруты статуса и отчёта используют одинаковые ограничения."""
    assert TestClient(api).get(f"/training/{value}/results").status_code == 422


def test_results_public_fields(api: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    """Служебные поля результата и отчёта не передаются клиенту."""
    from types import SimpleNamespace

    model = SimpleNamespace(id=9, name="RF", model_path="private")
    job = SimpleNamespace(
        configuration_id=2,
        report={"warnings": ["Проверить признаки"], "internal": "private"},
    )
    read = Mock(return_value=(model, [], job))
    monkeypatch.setattr(training, "get_results", read)
    response = TestClient(api).get("/training/12/results?user_id=99")
    assert response.status_code == 200
    assert "private" not in response.text
    assert response.json()["report"]["warnings"] == ["Проверить признаки"]
    assert read.call_args.args[1:] == (7, 12)


def test_models_require_auth() -> None:
    """Список моделей доступен только с JWT."""
    assert TestClient(create_app()).get("/models").status_code == 401


def test_models_public_fields(api: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    """Проверяет владельца запроса и точный состав публичного ответа."""
    from types import SimpleNamespace

    model = SimpleNamespace(
        id=11,
        training_job_id=35,
        user_id=7,
        name="RF",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        model_path="models/35/predictor",
        feature_schema=[
            {"name": "city", "dtype": "category", "categories": ["private"]},
            {"name": "area", "dtype": "float64"},
        ],
    )
    read = Mock(return_value=[model])
    monkeypatch.setattr(training, "list_models", read)
    response = TestClient(api).get("/models?user_id=99")
    assert response.status_code == 200
    assert response.json() == [
        {
            "model_id": 11,
            "job_id": 35,
            "model_name": "RF",
            "created_at": "2026-01-01T00:00:00Z",
            "feature_schema": [
                {"name": "city", "dtype": "category"},
                {"name": "area", "dtype": "float64"},
            ],
        }
    ]
    read.assert_called_once()
    assert read.call_args.args[1] == 7


def test_training_openapi(api: FastAPI) -> None:
    """Проверяет авторизацию и документированные ответы каждого маршрута."""
    paths = api.openapi()["paths"]
    for method, path, expected in [
        ("post", "/training", {200, 202, 401, 404, 409, 422, 503}),
        ("get", "/training/{id}", {200, 401, 404, 422, 503}),
        ("get", "/training/{id}/results", {200, 401, 404, 409, 422, 503}),
        ("get", "/models", {200, 401, 503}),
    ]:
        operation = paths[path][method]
        assert {"HTTPBearer": []} in operation["security"]
        assert {str(code) for code in expected} <= operation["responses"].keys()
