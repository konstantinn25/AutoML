"""Юнит-тесты view-модели ленты чата."""

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from server.web.views.chat import build_chat_view, build_tool_usage_text


def _ask_user_message(question: str) -> AIMessage:
    """Собирает ответ модели с прерывающим тулом ask_user."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "ask_user", "args": {"question": question}, "id": "call_1"}
        ],
    )


def test_chat_view_maps_roles() -> None:
    """Сообщения пользователя и агента попадают в ленту с ролями."""
    view = build_chat_view(
        [HumanMessage(content="Привет"), AIMessage(content="Здравствуй!")]
    )

    assert [message.role for message in view.messages] == ["user", "agent"]
    assert view.awaiting_user is False


def test_chat_view_shows_tool_usage_line() -> None:
    """Исполнение тула отображается серой строкой с именем инструмента."""
    history: list[AnyMessage] = [
        HumanMessage(content="Поставь задачу"),
        AIMessage(content="", tool_calls=[]),
        ToolMessage(
            content='{"config": true}', tool_call_id="call_1", name="submit_config"
        ),
    ]

    view = build_chat_view(history)

    assert [message.role for message in view.messages] == ["user", "tool"]
    assert view.messages[-1].text == "Использован инструмент <<submit_config>>"


def test_build_tool_usage_text_format() -> None:
    """Строка об использовании тула следует заданному формату."""
    assert build_tool_usage_text("submit_config") == (
        "Использован инструмент <<submit_config>>"
    )


def test_chat_view_ask_user_answer_shown_as_user_message() -> None:
    """Ответ пользователя на вопрос ask_user показывается как его сообщение."""
    history: list[AnyMessage] = [
        HumanMessage(content="Поставь задачу"),
        _ask_user_message("Какой таргет?"),
        ToolMessage(content="цена дома", tool_call_id="call_1", name="ask_user"),
    ]

    view = build_chat_view(history)

    assert [(message.role, message.text) for message in view.messages] == [
        ("user", "Поставь задачу"),
        ("agent", "Какой таргет?"),
        ("user", "цена дома"),
    ]


def test_chat_view_ask_user_question_and_awaiting() -> None:
    """Вопрос тула ask_user показывается как сообщение агента с признаком ожидания."""
    view = build_chat_view(
        [HumanMessage(content="Привет"), _ask_user_message("Какой таргет?")]
    )

    assert view.messages[-1].role == "agent"
    assert view.messages[-1].text == "Какой таргет?"
    assert view.awaiting_user is True


def test_chat_view_empty_history_is_empty_feed() -> None:
    """Пустая история даёт пустую ленту без признака ожидания."""
    view = build_chat_view([])

    assert view.messages == []
    assert view.awaiting_user is False
