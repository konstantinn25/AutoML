"""Endpoint-тесты создания сессий диалога"""

from collections.abc import Callable

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from server.auth.jwt import create_access_token

from tests.conftest import TEST_DATASET_ID


def test_create_dialog_returns_record(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """Создание сессии возвращает запись с UUID и начальной фазой"""
    app = make_app([AIMessage(content="ok")])
    client = TestClient(app)

    response = client.post(
        f"/api/v1/datasets/{TEST_DATASET_ID}/dialogs", headers=auth_headers
    )

    assert response.status_code == 200

    body = response.json()

    assert body["dataset_id"] == TEST_DATASET_ID
    assert body["user_id"] == 1
    assert body["status"] == "discussion"
    assert body["dialog_id"]


def test_dialog_creation_is_idempotent_per_pair(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """Повторное создание возвращает ту же сессию: один диалог на датасет"""
    app = make_app([AIMessage(content="ok")])
    client = TestClient(app)

    first = client.post(
        f"/api/v1/datasets/{TEST_DATASET_ID}/dialogs", headers=auth_headers
    ).json()
    second = client.post(
        f"/api/v1/datasets/{TEST_DATASET_ID}/dialogs", headers=auth_headers
    ).json()

    assert second["dialog_id"] == first["dialog_id"]


def test_unknown_dataset_rejected(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """Сессия для незарегистрированного датасета отклоняется с 404"""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.post("/api/v1/datasets/absent/dialogs", headers=auth_headers)

    assert response.status_code == 404


def test_foreign_dataset_rejected(
    make_app: Callable[..., FastAPI],
) -> None:
    """Датасет другого пользователя не виден: сессия не создаётся"""
    app = make_app([AIMessage(content="ok")])
    client = TestClient(app)

    foreign_headers = {
        "Authorization": "Bearer "
        + create_access_token(999, "intruder", app.state.container.settings)
    }

    response = client.post(
        f"/api/v1/datasets/{TEST_DATASET_ID}/dialogs", headers=foreign_headers
    )

    assert response.status_code == 404


def test_dialog_requires_auth(make_app: Callable[..., FastAPI]) -> None:
    """Создание сессии без токена отклоняется с 401"""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.post(f"/api/v1/datasets/{TEST_DATASET_ID}/dialogs")

    assert response.status_code == 401
