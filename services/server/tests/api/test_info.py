from collections.abc import Callable
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage


def test_info_returns_service_description(
    make_app: Callable[[list[Any]], FastAPI],
) -> None:
    """Info отвечает 200 и кратким описанием сервиса"""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.get("/info")

    assert response.status_code == 200

    payload = response.json()

    assert payload["name"] == "AutoML Server"
    assert isinstance(payload["version"], str)
    assert payload["version"]
    assert "AutoGluon Tabular" in payload["description"]
