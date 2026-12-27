"""Endpoint-тесты хода диалога с агентом"""

from collections.abc import Callable

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from server.auth.jwt import create_access_token
from server.service.container import AppContainer

from tests.conftest import TEST_DATASET_ID, TEST_USER_ID


def _ask_user_message(question: str) -> AIMessage:
    """Собирает ответ модели с прерывающим тулом ask_user"""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "ask_user", "args": {"question": question}, "id": "call_1"}
        ],
    )


def _create_dialog(
    client: TestClient,
    headers: dict[str, str],
    dataset_id: str = TEST_DATASET_ID,
) -> dict[str, str]:
    """Создаёт сессию диалога и возвращает её данные."""
    response = client.post(f"/api/v1/datasets/{dataset_id}/dialogs", headers=headers)

    assert response.status_code == 200

    data: dict[str, str] = response.json()
    return data


def test_chat_returns_plain_reply(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """Обычный ответ агента возвращается без признака ожидания"""
    app = make_app([AIMessage(content="Привет! Чем помочь?")])
    client = TestClient(app)
    dialog = _create_dialog(client, auth_headers)

    response = client.post(
        "/api/v1/chat",
        json={"dialog_id": dialog["dialog_id"], "message": "Привет"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json() == {
        "reply": "Привет! Чем помочь?",
        "awaiting_user": False,
        "tool_events": [],
    }


def test_history_accumulates_across_turns(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """История сессии накапливается между ходами"""
    app = make_app([AIMessage(content="Ответ агента")])
    client = TestClient(app)
    dialog = _create_dialog(client, auth_headers)

    for message in ("Первое", "Второе"):
        _ = client.post(
            "/api/v1/chat",
            json={"dialog_id": dialog["dialog_id"], "message": message},
            headers=auth_headers,
        )

    container: AppContainer = app.state.container
    history = container.messages.load_history(None, TEST_USER_ID, dialog["dialog_id"])

    assert len(history) == 4
    assert isinstance(history[0], HumanMessage)
    assert isinstance(history[1], AIMessage)
    assert isinstance(history[2], HumanMessage)
    assert isinstance(history[3], AIMessage)


def test_ask_user_interrupts_and_continues(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """Вопрос через ask_user прерывает ход, ответ пользователя доходит агенту"""
    app = make_app(
        [_ask_user_message("Какой таргет?"), AIMessage(content="Конфигурация готова")]
    )
    client = TestClient(app)
    dialog = _create_dialog(client, auth_headers)

    first = client.post(
        "/api/v1/chat",
        json={"dialog_id": dialog["dialog_id"], "message": "Поставь задачу"},
        headers=auth_headers,
    ).json()

    assert first == {
        "reply": "Какой таргет?",
        "awaiting_user": True,
        "tool_events": [],
    }

    second = client.post(
        "/api/v1/chat",
        json={"dialog_id": dialog["dialog_id"], "message": "цена дома"},
        headers=auth_headers,
    ).json()

    assert second == {
        "reply": "Конфигурация готова",
        "awaiting_user": False,
        "tool_events": [],
    }

    container: AppContainer = app.state.container
    history = container.messages.load_history(None, TEST_USER_ID, dialog["dialog_id"])
    tool_messages = [message for message in history if isinstance(message, ToolMessage)]

    assert len(tool_messages) == 1
    assert tool_messages[0].content == "цена дома"


def test_tool_events_carried_in_response(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """События исполнения тулов переносятся в ответ API"""
    app = make_app(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "search_columns", "args": {"query": "label"}, "id": "c1"}
                ],
            ),
            AIMessage(content="Нашёл таргет"),
        ]
    )
    client = TestClient(app)
    dialog = _create_dialog(client, auth_headers)

    response = client.post(
        "/api/v1/chat",
        json={"dialog_id": dialog["dialog_id"], "message": "Ищи таргет"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["tool_events"] == [
        {"type": "tool_usage", "name": "search_columns", "status": "ok"}
    ]


def test_task_submission_awaits_confirmation(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """submit_task завершает ход: постановка уходит клиенту, сессия ждёт подтверждения"""
    app = make_app(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_task",
                        "args": {"target": "label", "problem_type": "binary"},
                        "id": "task1",
                    }
                ],
            ),
            AIMessage(content="Готов"),
        ]
    )
    client = TestClient(app)
    dialog = _create_dialog(client, auth_headers)

    response = client.post(
        "/api/v1/chat",
        json={"dialog_id": dialog["dialog_id"], "message": "Поставь задачу"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    body = response.json()

    assert body["task"] == {"target": "label", "problem_type": "binary"}
    assert body["tool_events"] == [
        {"type": "tool_usage", "name": "submit_task", "status": "ok"}
    ]

    container: AppContainer = app.state.container
    record = container.dialogs.get(None, dialog["dialog_id"])

    assert record is not None
    assert record.status == "awaiting_confirmation"


def test_confirmation_prepares_train_and_unlocks_tools(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """Подтверждение готовит train, сбрасывает граф и переводит сессию в configuring"""
    app = make_app(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_task",
                        "args": {"target": "label", "problem_type": "binary"},
                        "id": "task1",
                    }
                ],
            ),
            AIMessage(content="Продолжаем конфигурацию"),
        ]
    )
    client = TestClient(app)
    dialog = _create_dialog(client, auth_headers)

    _ = client.post(
        "/api/v1/chat",
        json={"dialog_id": dialog["dialog_id"], "message": "Поставь задачу"},
        headers=auth_headers,
    )

    confirm = client.post(
        f"/api/v1/chat/{dialog['dialog_id']}/confirm-task", headers=auth_headers
    )

    assert confirm.status_code == 200
    assert confirm.json()["status"] == "configuring"

    container: AppContainer = app.state.container
    record = container.datasets.get(None, TEST_DATASET_ID, TEST_USER_ID)

    assert record is not None
    assert record.facts.train is not None
    assert record.facts.target == "label"

    second = client.post(
        "/api/v1/chat",
        json={"dialog_id": dialog["dialog_id"], "message": "Продолжай"},
        headers=auth_headers,
    )

    assert second.status_code == 200
    assert second.json() == {
        "reply": "Продолжаем конфигурацию",
        "awaiting_user": False,
        "tool_events": [],
    }


def test_confirm_without_pending_task_rejected(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """Подтверждение без постановки задачи отклоняется до подготовки train"""
    app = make_app([AIMessage(content="Ответ")])
    client = TestClient(app)
    dialog = _create_dialog(client, auth_headers)

    response = client.post(
        f"/api/v1/chat/{dialog['dialog_id']}/confirm-task", headers=auth_headers
    )

    assert response.status_code == 409


def test_unknown_dialog_rejected(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """Ход по несуществующей сессии отклоняется до запуска цикла агента"""
    app = make_app([AIMessage(content="Ответ")])
    client = TestClient(app)

    response = client.post(
        "/api/v1/chat",
        json={"dialog_id": "missing", "message": "Привет"},
        headers=auth_headers,
    )

    assert response.status_code == 404
    assert (
        app.state.container.messages.load_history(None, TEST_USER_ID, "missing") == []
    )


def test_foreign_dialog_rejected(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """Сессия другого пользователя недоступна по его идентификатору"""
    app = make_app([AIMessage(content="Ответ")])
    client = TestClient(app)
    dialog = _create_dialog(client, auth_headers)

    foreign_headers = {
        "Authorization": "Bearer "
        + create_access_token(999, "intruder", app.state.container.settings)
    }

    response = client.post(
        "/api/v1/chat",
        json={"dialog_id": dialog["dialog_id"], "message": "Привет"},
        headers=foreign_headers,
    )

    assert response.status_code == 403


def test_empty_message_rejected(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """Пустое сообщение отклоняется схемой запроса"""
    app = make_app([AIMessage(content="ok")])
    client = TestClient(app)
    dialog = _create_dialog(client, auth_headers)

    response = client.post(
        "/api/v1/chat",
        json={"dialog_id": dialog["dialog_id"], "message": ""},
        headers=auth_headers,
    )

    assert response.status_code == 422


def test_submit_config_reads_config_and_launch_sends_to_worker(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """submit_config возвращает конфигурацию; запуск обучения уходит в worker"""
    app = make_app(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_task",
                        "args": {"target": "label", "problem_type": "binary"},
                        "id": "task1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_config",
                        "args": {"target": "label", "task_type": "binary"},
                        "id": "config1",
                    }
                ],
            ),
        ]
    )
    client = TestClient(app)
    dialog = _create_dialog(client, auth_headers)

    _ = client.post(
        "/api/v1/chat",
        json={"dialog_id": dialog["dialog_id"], "message": "Поставь задачу"},
        headers=auth_headers,
    )
    _ = client.post(
        f"/api/v1/chat/{dialog['dialog_id']}/confirm-task", headers=auth_headers
    )

    config_turn = client.post(
        "/api/v1/chat",
        json={"dialog_id": dialog["dialog_id"], "message": "Собери конфигурацию"},
        headers=auth_headers,
    )

    assert config_turn.status_code == 200
    body = config_turn.json()

    assert body["config"] is not None
    assert body["config"]["dataset_id"] == TEST_DATASET_ID
    assert body["config"]["config"]
    assert body["config"]["settings"]

    container: AppContainer = app.state.container
    record = container.dialogs.get(None, dialog["dialog_id"])

    assert record is not None
    assert record.status == "config_ready"

    launched = client.post(
        f"/api/v1/chat/{dialog['dialog_id']}/launch-training", headers=auth_headers
    )

    assert launched.status_code == 200
    assert launched.json()["status"] == "training"

    payload = container.worker.get(dialog["dialog_id"])

    assert payload is not None
    assert payload.dataset_id == TEST_DATASET_ID
    assert payload.train_fingerprint == body["config"]["train_fingerprint"]


def test_launch_without_config_rejected(
    make_app: Callable[..., FastAPI],
    auth_headers: dict[str, str],
) -> None:
    """Запуск обучения без конфигурации отклоняется по фазе сессии"""
    app = make_app([AIMessage(content="Ответ")])
    client = TestClient(app)
    dialog = _create_dialog(client, auth_headers)

    response = client.post(
        f"/api/v1/chat/{dialog['dialog_id']}/launch-training", headers=auth_headers
    )

    assert response.status_code == 409
    assert "Нет конфигурации" in response.json()["detail"]
    assert app.state.container.worker.get(dialog["dialog_id"]) is None
