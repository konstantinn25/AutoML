from collections.abc import Callable
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage


def test_healthz_returns_ok(make_app: Callable[[list[Any]], FastAPI]) -> None:
    """Healthcheck отвечает 200 и статусом ok"""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
