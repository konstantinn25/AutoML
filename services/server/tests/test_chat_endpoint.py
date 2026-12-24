from collections.abc import Callable

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.conftest import TEST_DATASET_ID


def _ask_user_message(question: str) -> AIMessage:
    """Собирает ответ модели с прерывающим тулом ask_user"""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "ask_user", "args": {"question": question}, "id": "call_1"}
        ],
    )


def test_chat_returns_plain_reply(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """Обычный ответ агента возвращается без признака ожидания"""
    app = make_app([AIMessage(content="Привет! Чем помочь?")])
    client = TestClient(app)

    response = client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "Привет", "dataset_id": TEST_DATASET_ID},
    )

    assert response.status_code == 200
    assert response.json() == {"reply": "Привет! Чем помочь?", "awaiting_user": False}


def test_history_accumulates_across_turns(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """История сессии накапливается между ходами"""
    app = make_app([AIMessage(content="Ответ агента")])
    client = TestClient(app)

    _ = client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "Первое", "dataset_id": TEST_DATASET_ID},
    )

    _ = client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "Второе", "dataset_id": TEST_DATASET_ID},
    )

    history = app.state.store.load_history("s1")
    assert len(history) == 3
    assert isinstance(history[0], HumanMessage)


def test_ask_user_interrupts_and_continues(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """Вопрос через ask_user прерывает ход, ответ пользователя доходит агенту"""
    app = make_app(
        [_ask_user_message("Какой таргет?"), AIMessage(content="Конфигурация готова")]
    )
    client = TestClient(app)

    first = client.post(
        "/api/v1/chat",
        json={
            "session_id": "s1",
            "message": "Поставь задачу",
            "dataset_id": TEST_DATASET_ID,
        },
    ).json()

    assert first == {"reply": "Какой таргет?", "awaiting_user": True}

    second = client.post(
        "/api/v1/chat",
        json={
            "session_id": "s1",
            "message": "цена дома",
            "dataset_id": TEST_DATASET_ID,
        },
    ).json()

    assert second == {"reply": "Конфигурация готова", "awaiting_user": False}

    history = app.state.store.load_history("s1")
    tool_messages = [message for message in history if isinstance(message, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].content == "цена дома"


def test_empty_message_rejected(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """Пустое сообщение отклоняется схемой запроса"""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "", "dataset_id": TEST_DATASET_ID},
    )

    assert response.status_code == 422


def test_dataset_id_required_before_cycle(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """Без привязки датасета ход отклоняется схемой, цикл агента не запускается"""
    client = TestClient(make_app([AIMessage(content="Ответ")]))

    response = client.post(
        "/api/v1/chat", json={"session_id": "s1", "message": "Привет"}
    )

    assert response.status_code == 422


def test_unknown_dataset_rejected_before_cycle(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """Незарегистрированный датасет отклоняется до запуска цикла агента"""
    app = make_app([AIMessage(content="Ответ")])
    client = TestClient(app)

    response = client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "Привет", "dataset_id": "absent"},
    )

    assert response.status_code == 404
    assert app.state.store.load_history("s1") == []
