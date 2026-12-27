"""Endpoint-тесты веб-интерфейса на сервисном слое диалога."""

from collections.abc import Callable

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from server.service.container import AppContainer

from tests.conftest import (
    DATASET_CSV_ENCODED,
    TEST_DATASET_ID,
    TEST_USER_ID,
)

OTHER_DATASET_FILENAME = "second.csv"
OTHER_DATASET_ID = "second"

OTHER_USER_ID = TEST_USER_ID + 1


def _container(app: FastAPI) -> AppContainer:
    """Составной корень приложения."""
    container: AppContainer = app.state.container

    return container


def _upload(
    filename: str = f"{TEST_DATASET_ID}.csv",
    content: bytes = DATASET_CSV_ENCODED,
) -> dict[str, tuple[str, bytes, str]]:
    """Multipart-файл для формы нового диалога."""
    return {"file": (filename, content, "text/csv")}


def _open_dialog(
    app: FastAPI, client: TestClient, filename: str = f"{TEST_DATASET_ID}.csv"
) -> str:
    """Открывает диалог веб-формой; возвращает идентификатор диалога."""
    response = client.post("/chat/dialogs", files=_upload(filename))

    assert response.status_code == 200

    dialogs = _container(app).dialogs.list_for_user(None, TEST_USER_ID)

    assert dialogs, "Диалог не создан"

    return dialogs[-1].dialog_id


def _history(app: FastAPI, dialog_id: str) -> list[AnyMessage]:
    """История диалога тестового пользователя."""
    return _container(app).messages.load_history(None, TEST_USER_ID, dialog_id)


def _save_history(app: FastAPI, dialog_id: str, *messages: AnyMessage) -> None:
    """Записывает историю диалога тестового пользователя напрямую в хранилище."""
    _container(app).messages.save(None, TEST_USER_ID, dialog_id, list(messages))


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


def _submit_config_message() -> AIMessage:
    """Собирает ответ модели с терминальным тулом submit_config."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "submit_config",
                "args": {"target": "label", "task_type": "binary"},
                "id": "call_2",
            }
        ],
    )


def test_root_redirects_to_ui(make_app: Callable[[list[AIMessage]], FastAPI]) -> None:
    """Корень перенаправляет на главную страницу интерфейса."""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.get("/", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == "/chat"


def test_ui_requires_login(make_app: Callable[[list[AIMessage]], FastAPI]) -> None:
    """Без входа /chat редиректит на страницу логина."""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.get("/chat", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_htmx_unauthorized_gets_hx_redirect(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """Неавторизованный htmx-запрос получает заголовок HX-Redirect."""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.get(
        "/chat", headers={"HX-Request": "true"}, follow_redirects=False
    )

    assert response.status_code == 303
    assert response.headers["hx-redirect"] == "/login"


def test_login_page_shows_form(make_app: Callable[[list[AIMessage]], FastAPI]) -> None:
    """Страница логина содержит форму входа."""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.get("/login")

    assert response.status_code == 200
    assert 'name="username"' in response.text
    assert 'name="password"' in response.text


def test_login_wrong_credentials_shows_error(
    make_app: Callable[[list[AIMessage]], FastAPI],
) -> None:
    """Неверные учётные данные возвращают форму с ошибкой и 401."""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.post("/login", data={"username": "tester", "password": "wrong"})

    assert response.status_code == 401
    assert "Неверные учётные данные" in response.text


def test_login_success_sets_cookie_and_redirects(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Успех входа ставит HttpOnly-cookie и редиректит на /chat."""
    client = TestClient(make_app([AIMessage(content="ok")]))

    response = client.post("/login", data=auth_credentials, follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/chat"
    assert "automl_access_token" in client.cookies


def test_logout_clears_cookie(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Выход сбрасывает cookie входа и возвращает на страницу логина."""
    client = TestClient(make_app([AIMessage(content="ok")]))
    client.post("/login", data=auth_credentials)

    response = client.post("/logout", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/login"
    assert client.cookies.get("automl_access_token") is None


def test_ui_without_dialogs_shows_start_controls(
    make_ui_client: Callable[[list[AIMessage]], TestClient],
) -> None:
    """Без диалогов правая панель показывает запуск агента и меню диалогов."""
    client = make_ui_client([])

    response = client.get("/chat")

    assert response.status_code == 200
    assert "Запустить агента" in response.text
    assert 'id="dialog-list"' in response.text


def test_create_dialog_returns_chat_and_updates_menu(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Создание диалога возвращает панель чата и обновляет меню (OOB)."""
    app = make_app([AIMessage(content="Ответ агента")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    response = client.post("/chat/dialogs", files=_upload())

    assert response.status_code == 200
    assert 'id="chat-pane"' in response.text
    assert "hx-swap-oob" in response.text
    assert len(_container(app).dialogs.list_for_user(None, TEST_USER_ID)) == 1


def test_create_dialog_registers_uploaded_file(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Загруженный файл регистрируется: структурный профиль и путь к таблице."""
    app = make_app([AIMessage(content="ok")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    response = client.post("/chat/dialogs", files=_upload("my data v1.csv"))

    assert response.status_code == 200

    container = _container(app)
    record = container.datasets.get(None, "my_data_v1", TEST_USER_ID)
    dialog_id = container.dialogs.list_for_user(None, TEST_USER_ID)[-1].dialog_id
    dialog = container.dialogs.get(None, dialog_id)

    assert record is not None
    assert record.raw_data_path is not None
    assert record.facts.structure.columns
    assert dialog is not None
    assert dialog.dataset_id == "my_data_v1"


def test_create_dialog_reopens_existing_dialog(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Повторная загрузка того же файла переоткрывает диалог с историей."""
    app = make_app([_ask_user_message("Какой таргет?")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)
    _ = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Поставь задачу"}
    )

    second = client.post("/chat/dialogs", files=_upload())

    assert second.status_code == 200
    assert len(_container(app).dialogs.list_for_user(None, TEST_USER_ID)) == 1
    assert len(_history(app, dialog_id)) == 2
    assert "Какой таргет?" in second.text


def test_create_dialog_requires_file(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Без файла диалог не создаётся."""
    app = make_app([AIMessage(content="ok")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    response = client.post("/chat/dialogs")

    assert response.status_code == 422
    assert _container(app).dialogs.list_for_user(None, TEST_USER_ID) == []


def test_create_dialog_invalid_file_shows_error(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Файл, который не читается как CSV, отклоняется сообщением."""
    app = make_app([AIMessage(content="ok")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    response = client.post("/chat/dialogs", files=_upload("broken.csv", content=b""))

    assert response.status_code == 200
    assert "Не удалось прочитать файл датасета" in response.text
    assert _container(app).dialogs.list_for_user(None, TEST_USER_ID) == []


def test_switch_dialog_moves_active_highlight(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Переключение диалога переносит активную подсветку на выбранный пункт меню."""
    app = make_app([AIMessage(content="ok")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    first = _open_dialog(app, client)
    _save_history(app, first, HumanMessage(content="Первый"))

    second = _open_dialog(app, client, OTHER_DATASET_FILENAME)
    _save_history(app, second, HumanMessage(content="Второй"))

    response = client.get(f"/chat/dialogs/{first}")

    assert response.status_code == 200
    assert response.text.count("dialog-item is-active") == 1

    before_second_item = response.text.split(f'hx-get="/chat/dialogs/{second}"')[0]
    assert "dialog-item is-active" in before_second_item


def test_send_message_shows_reply(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Сообщение пользователя доходит до агента, ответ попадает в ленту."""
    app = make_app([AIMessage(content="Ответ агента")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Привет"}
    )

    assert response.status_code == 200
    assert "Ответ агента" in response.text
    assert "message--user" not in response.text

    history = _history(app, dialog_id)

    assert isinstance(history[0], HumanMessage)
    assert len(history) == 2


def test_send_message_handles_ask_user_question(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Вопрос тула ask_user показывается в ленте с признаком ожидания."""
    app = make_app([_ask_user_message("Какой таргет?")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Поставь задачу"}
    )

    assert response.status_code == 200
    assert "Какой таргет?" in response.text
    assert "Агент ждёт вашего ответа" in response.text


def test_send_message_shows_tool_usage_line(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Использование тула агентом отображается серой строкой в ленте."""
    app = make_app(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "get_capabilities", "args": {}, "id": "call_1"}],
            ),
            AIMessage(content="Вот возможности"),
        ]
    )

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Что ты умеешь?"}
    )

    assert response.status_code == 200
    assert "Использован инструмент &lt;&lt;get_capabilities&gt;&gt;" in response.text
    assert "Вот возможности" in response.text


def test_ask_user_answer_stored_and_rendered_as_user_message(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Ответ на вопрос агента хранится как ToolMessage и виден в ленте как свой."""
    app = make_app([_ask_user_message("Какой таргет?"), AIMessage(content="Принято")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    _ = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Поставь задачу"}
    )
    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "цена дома"}
    )

    assert response.status_code == 200
    assert "Принято" in response.text

    history = _history(app, dialog_id)
    tool_messages = [message for message in history if isinstance(message, ToolMessage)]

    assert len(tool_messages) == 1
    assert tool_messages[0].content == "цена дома"

    page = client.get("/chat", params={"dialog": dialog_id})

    assert "цена дома" in page.text
    assert "message--user" in page.text


def test_empty_message_not_sent_to_agent(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Пустое сообщение игнорируется без запуска агента."""
    app = make_app([AIMessage(content="Не должно появиться")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "   "}
    )

    assert response.status_code == 204
    assert "Не должно появиться" not in response.text
    assert _history(app, dialog_id) == []


def test_message_field_is_required(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Запрос без поля message отклоняется: клиент шлёт FormData до блокировки формы."""
    app = make_app([AIMessage(content="Не должно появиться")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(f"/chat/dialogs/{dialog_id}/messages", data={})

    assert response.status_code == 422
    assert "Не должно появиться" not in response.text
    assert _history(app, dialog_id) == []


def test_unknown_dialog_returns_404(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Обращение к несуществующему диалогу возвращает 404."""
    client = TestClient(make_app([AIMessage(content="ok")]))
    _ = client.post("/login", data=auth_credentials)

    assert client.get("/chat/dialogs/unknown").status_code == 404
    assert (
        client.post(
            "/chat/dialogs/unknown/messages", data={"message": "текст"}
        ).status_code
        == 404
    )
    assert client.post("/chat/dialogs/unknown/confirm-task").status_code == 404


def test_foreign_dialog_hidden_and_403(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Чужой диалог недоступен (403, как в API) и не виден в меню."""
    app = make_app([AIMessage(content="ok")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    foreign = _container(app).dialogs.get_or_create(
        None, OTHER_USER_ID, TEST_DATASET_ID
    )

    page = client.get("/chat")

    assert client.get(f"/chat/dialogs/{foreign.dialog_id}").status_code == 403
    assert (
        client.post(
            f"/chat/dialogs/{foreign.dialog_id}/messages",
            data={"message": "текст"},
        ).status_code
        == 403
    )
    assert foreign.dialog_id not in page.text


def test_chat_page_renders_selected_dialog_history(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Полная страница показывает историю выбранного диалога и активный пункт меню."""
    app = make_app([AIMessage(content="ok")])
    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    first = _open_dialog(app, client)
    _save_history(
        app,
        first,
        HumanMessage(content="Задача про цены"),
        AIMessage(content="Уточните таргет"),
    )

    second = _open_dialog(app, client, OTHER_DATASET_FILENAME)
    _save_history(app, second, HumanMessage(content="Другой диалог"))

    response = client.get("/chat", params={"dialog": first})

    assert response.status_code == 200
    assert "Уточните таргет" in response.text
    assert "Задача про цены" in response.text
    assert "dialog-item is-active" in response.text


def test_chat_page_falls_back_to_latest_dialog(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Без параметра выбирается последний созданный диалог."""
    app = make_app([AIMessage(content="ok")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    first = _open_dialog(app, client)
    _save_history(app, first, HumanMessage(content="Первый"))

    second = _open_dialog(app, client, OTHER_DATASET_FILENAME)
    _save_history(app, second, HumanMessage(content="Второй"))

    response = client.get("/chat")

    assert response.status_code == 200
    assert "Второй" in response.text


def test_send_message_runs_dialog_of_bound_dataset(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Ход диалога выполняется по датасету, выбранному при создании диалога."""
    app = make_app([AIMessage(content="Ответ агента")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client, OTHER_DATASET_FILENAME)

    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Привет"}
    )

    record = _container(app).dialogs.get(None, dialog_id)

    assert response.status_code == 200
    assert "Ответ агента" in response.text
    assert record is not None
    assert record.dataset_id == OTHER_DATASET_ID
    assert len(_history(app, dialog_id)) == 2


def test_submit_task_sets_awaiting_confirmation(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Тул submit_task переводит диалог в фазу ожидания подтверждения."""
    app = make_app([_submit_task_message()])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Поставь задачу"}
    )

    record = _container(app).dialogs.get(None, dialog_id)

    assert response.status_code == 200
    assert "Постановка задачи готова" in response.text
    assert record is not None
    assert record.status == "awaiting_confirmation"


def test_confirm_task_prepares_train(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Подтверждение готовит train и переводит диалог в фазу configuring."""
    app = make_app([_submit_task_message(), AIMessage(content="Продолжаем")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    _ = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Поставь задачу"}
    )
    page = client.get("/chat", params={"dialog": dialog_id})

    assert "Подтвердить и подготовить train" in page.text
    assert "label" in page.text

    response = client.post(f"/chat/dialogs/{dialog_id}/confirm-task")

    container = _container(app)

    record = container.dialogs.get(None, dialog_id)
    dataset = container.datasets.get(None, TEST_DATASET_ID, TEST_USER_ID)

    assert response.status_code == 200
    assert "Постановка задачи готова" not in response.text
    assert record is not None
    assert record.status == "configuring"
    assert dataset is not None
    assert dataset.facts.train is not None


def test_confirm_task_without_pending_task_shows_error(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Подтверждение без постановки задачи показывает ошибку и не меняет фазу."""
    app = make_app([AIMessage(content="ok")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(f"/chat/dialogs/{dialog_id}/confirm-task")

    record = _container(app).dialogs.get(None, dialog_id)

    assert response.status_code == 200
    assert "Нет постановки задачи" in response.text
    assert record is not None
    assert record.status == "discussion"


def test_menu_shows_awaiting_status_badge(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Меню помечает диалог в фазе ожидания подтверждения."""
    app = make_app([_submit_task_message()])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    _ = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Поставь задачу"}
    )
    page = client.get("/chat")

    assert page.status_code == 200
    assert "dialog-status--wait" in page.text


def test_confirm_task_runs_configuration_turn_and_launch_sends_to_worker(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Подтверждение задачи автоматически запускает ход конфигурации: панель в потоке."""
    app = make_app([_submit_task_message(), _submit_config_message()])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    _ = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Поставь задачу"}
    )

    response = client.post(f"/chat/dialogs/{dialog_id}/confirm-task")

    assert response.status_code == 200
    assert "Использован инструмент" in response.text
    assert "Конфигурация готова" in response.text
    assert "Подтвердить и запустить обучение" in response.text
    assert "presets" in response.text
    assert "ignored_columns" in response.text

    record = _container(app).dialogs.get(None, dialog_id)

    assert record is not None
    assert record.status == "config_ready"

    page = client.get("/chat", params={"dialog": dialog_id})

    assert "Подтвердить и запустить обучение" in page.text

    launched = client.post(f"/chat/dialogs/{dialog_id}/launch-training")

    assert launched.status_code == 200
    assert "Обучение запущено" in launched.text
    assert "Подтвердить и запустить обучение" not in launched.text

    record = _container(app).dialogs.get(None, dialog_id)

    assert record is not None
    assert record.status == "training"

    payload = _container(app).worker.get(dialog_id)

    assert payload is not None
    assert payload.dataset_id == TEST_DATASET_ID


def test_config_update_after_launch_returns_to_config_ready(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """После запуска можно писать агенту и обновить конфигурацию: панель возвращается."""
    app = make_app([_submit_task_message(), _submit_config_message()])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    _ = client.post(
        f"/chat/dialogs/{dialog_id}/messages", data={"message": "Поставь задачу"}
    )
    _ = client.post(f"/chat/dialogs/{dialog_id}/confirm-task")
    _ = client.post(f"/chat/dialogs/{dialog_id}/launch-training")

    updated_turn = client.post(
        f"/chat/dialogs/{dialog_id}/messages",
        data={"message": "Обнови конфигурацию"},
    )

    record = _container(app).dialogs.get(None, dialog_id)

    assert updated_turn.status_code == 200
    assert "Подтвердить и запустить обучение" in updated_turn.text
    assert record is not None
    assert record.status == "config_ready"


def test_launch_without_config_shows_error(
    make_app: Callable[[list[AIMessage]], FastAPI],
    auth_credentials: dict[str, str],
) -> None:
    """Запуск обучения без конфигурации показывает ошибку и не меняет фазу."""
    app = make_app([AIMessage(content="ok")])

    client = TestClient(app)
    _ = client.post("/login", data=auth_credentials)

    dialog_id = _open_dialog(app, client)

    response = client.post(f"/chat/dialogs/{dialog_id}/launch-training")

    record = _container(app).dialogs.get(None, dialog_id)

    assert response.status_code == 200
    assert "Нет конфигурации" in response.text
    assert record is not None
    assert record.status == "discussion"
