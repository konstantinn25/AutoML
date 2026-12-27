"""Фикстуры тестов веб-интерфейса."""

from collections.abc import Callable

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage


@pytest.fixture()
def make_ui_client(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> Callable[[list[AIMessage]], TestClient]:
    """Фабрика клиента с выполненным входом через форму логина."""

    def _make(responses: list[AIMessage]) -> TestClient:
        client = TestClient(make_app(responses))

        login = client.post("/login", data=auth_credentials, follow_redirects=False)
        assert login.status_code == 303

        return client

    return _make
