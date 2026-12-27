"""Тесты потоковой передачи хода диалога в веб-интерфейсе."""

import asyncio
from collections.abc import AsyncIterator, Callable

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from server.service.container import AppContainer
from server.web.streaming import (
    FRAGMENT_SEPARATOR,
    stream_chat_turn,
)

from tests.conftest import DATASET_CSV, TEST_DATASET_ID, TEST_USER_ID


def _ask_user_message(question: str) -> AIMessage:
    """Собирает ответ модели с прерывающим тулом ask_user."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "ask_user", "args": {"question": question}, "id": "call_1"}
        ],
    )


def _submit_task_message() -> AIMessage:
    """Собирает ответ модели с терминальным тулом submit_task."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "submit_task",
                "args": {"target": "label", "problem_type": "binary"},
                "id": "call_1",
            }
        ],
    )


def _upload(
    filename: str = f"{TEST_DATASET_ID}.csv",
) -> dict[str, tuple[str, bytes, str]]:
    """Multipart-файл для формы нового диалога."""
    return {"file": (filename, DATASET_CSV.encode("utf-8"), "text/csv")}


def _collect(stream: AsyncIterator[str]) -> list[str]:
    """Собирает асинхронный поток в список строк."""

    async def _run() -> list[str]:
        return [chunk async for chunk in stream]

    return asyncio.run(_run())


def _open_dialog(
    app: FastAPI,
    client: TestClient,
) -> str:
    """Открывает диалог веб-формой; возвращает идентификатор диалога."""

    response = client.post("/chat/dialogs", files=_upload())

    assert response.status_code == 200

    container: AppContainer = app.state.container
    dialogs = container.dialogs.list_for_user(None, TEST_USER_ID)

    assert dialogs, "Диалог не создан"

    return str(dialogs[-1].dialog_id)


def test_stream_tool_line_before_answer(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Строка об использовании тула появляется в потоке до итогового ответа."""
    app = make_app(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "get_capabilities", "args": {}, "id": "call_1"}],
            ),
            AIMessage(content="Готово"),
        ]
    )

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Собери конфигурацию"}
    )

    body = response.text
    tool_pos = body.index("Использован инструмент")
    answer_pos = body.index("Готово")

    assert tool_pos < answer_pos


def test_stream_without_client_side_elements(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Сообщение пользователя и «Думаю...» рисует клиент, в потоке их нет."""
    app = make_app([AIMessage(content="Ответ агента")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Привет"}
    )

    body = response.text

    assert "Ответ агента" in body
    assert "message--user" not in body
    assert "Думаю" not in body


def test_stream_ask_user_question(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Вопрос ask_user приходит итоговым абзацем агента вместе с примечанием."""
    app = make_app([_ask_user_message("Какой таргет?")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Поставь задачу"}
    )

    body = response.text

    assert "Какой таргет?" in body
    assert "Агент ждёт вашего ответа" in body


def test_stream_escapes_html_in_answer(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """HTML в итоговом ответе агента экранируется."""
    app = make_app([AIMessage(content="Формула a<b & c")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Проверка"}
    )

    body = response.text

    assert "a&lt;b &amp; c" in body
    assert "<b>" not in body


def test_stream_confirmation_block_and_menu_update(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Тул submit_task завершает поток блоком подтверждения и обновлением меню."""
    app = make_app([_submit_task_message(), AIMessage(content="Готово")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Поставь задачу"}
    )

    body = response.text

    assert "Постановка задачи готова" in body
    assert "label" in body
    assert "binary" in body
    assert 'hx-swap-oob="true"' in body


def test_stream_chat_turn_chunk_sequence(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """Генератор потока: строки тулов идут до итогового абзаца агента."""
    app = make_app(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "submit_config", "args": {}, "id": "call_1"}],
            ),
            AIMessage(content="Ответ агента"),
        ]
    )

    container: AppContainer = app.state.container

    record = container.dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)

    chunks = _collect(
        stream_chat_turn(container, None, record.dialog_id, TEST_USER_ID, "Привет")
    )

    assert chunks[0].startswith('<div class="tool-note">')
    assert chunks[1].startswith('<article class="message message--agent">')

    history = container.messages.load_history(None, TEST_USER_ID, record.dialog_id)

    assert len(history) == 4


def test_stream_chat_turn_unknown_dialog_renders_error(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """Ошибка сервиса диалога превращается в плашку в потоке."""
    app = make_app([AIMessage(content="Не должно появиться")])

    container: AppContainer = app.state.container

    chunks = _collect(
        stream_chat_turn(container, None, "missing", TEST_USER_ID, "текст")
    )

    assert any('class="chat-error"' in chunk for chunk in chunks)
    assert all("Не должно появиться" not in chunk for chunk in chunks)


def test_stream_fragments_are_framed_for_client(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """Каждый фрагмент потока завершается разделителем для прогрессивного рендера."""
    app = make_app([AIMessage(content="Ответ агента")])

    container: AppContainer = app.state.container
    record = container.dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)

    chunks = _collect(
        stream_chat_turn(container, None, record.dialog_id, TEST_USER_ID, "Привет")
    )

    assert chunks
    assert all(chunk.endswith(FRAGMENT_SEPARATOR) for chunk in chunks)

    body = "".join(chunks)

    # Разделитель не может встретиться внутри фрагмента: контент экранируется
    assert body.count(FRAGMENT_SEPARATOR) == len(chunks)


def test_stream_escapes_separator_like_content(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """Экранированный текст агента не создаёт лишних разделителей фрагментов."""
    app = make_app([AIMessage(content="Комментарий <!--fragment--> в тексте")])

    container: AppContainer = app.state.container
    record = container.dialog_service.start_dialog(None, TEST_USER_ID, TEST_DATASET_ID)

    chunks = _collect(
        stream_chat_turn(container, None, record.dialog_id, TEST_USER_ID, "Проверка")
    )

    escaped = "Комментарий &lt;!--fragment--&gt; в тексте"

    assert any(escaped in chunk for chunk in chunks)
