"""Endpoint-тесты аутентификации."""

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage


def test_token_returns_bearer_token(
    make_app: Callable[[list[Any]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Успешная аутентификация возвращает bearer-токен."""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.post("/api/v1/token", json=auth_credentials)

    assert response.status_code == 200

    payload = response.json()

    assert payload["token_type"] == "bearer"
    assert payload["access_token"]


def test_token_rejects_wrong_password(
    make_app: Callable[[list[Any]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Неверный пароль отклоняется с 401."""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.post(
        "/api/v1/token",
        json={**auth_credentials, "password": "wrong"},
    )

    assert response.status_code == 401


def test_chat_without_token_rejected(make_app: Callable[[list[Any]], FastAPI]) -> None:
    """Запрос к защищённому маршруту без токена отклоняется с 401."""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "Привет"},
    )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_chat_with_broken_token_rejected(
    make_app: Callable[[list[Any]], FastAPI],
) -> None:
    """Запрос с некорректным токеном отклоняется с 401."""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "Привет"},
        headers={"Authorization": "Bearer broken.token.value"},
    )

    assert response.status_code == 401


def test_health_stays_open(make_app: Callable[[list[Any]], FastAPI]) -> None:
    """Служебный маршрут health остаётся открытым без токена."""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.get("/health")

    assert response.status_code == 200
