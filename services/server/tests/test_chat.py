from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolMessage,
)
from server.agent.chat import (
    append_user_message,
    extract_reply,
    is_interrupt_pending,
)


def _ask_user(question: str, call_id: str = "call_1") -> AIMessage:
    """Собирает сообщение агента с прерывающим тулом ask_user"""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "ask_user", "args": {"question": question}, "id": call_id}
        ],
    )


def test_interrupt_pending_false_on_empty_and_plain_history() -> None:
    """Прерывание не распознаётся на пустой истории и после обычных сообщений"""
    assert not is_interrupt_pending([])
    assert not is_interrupt_pending([HumanMessage(content="Привет")])
    assert not is_interrupt_pending([HumanMessage(content="А"), AIMessage(content="Б")])


def test_interrupt_pending_true_after_ask_user() -> None:
    """Прерывание распознаётся после сообщения с тулом ask_user"""
    assert is_interrupt_pending([HumanMessage(content="А"), _ask_user("Вопрос?")])


def test_append_user_message_plain_becomes_human_message() -> None:
    """Сообщение без ожидающего вопроса добавляется как HumanMessage"""
    history: list[AnyMessage] = [AIMessage(content="Ответ")]

    updated = append_user_message(history, "Привет")

    assert updated[-1] == HumanMessage(content="Привет")


def test_append_user_message_after_interrupt_becomes_tool_result() -> None:
    """Ответ пользователя на вопрос агента становится ToolMessage с данными тула."""
    history: list[AnyMessage] = [
        HumanMessage(content="Поставь задачу"),
        _ask_user("Какой таргет?"),
    ]

    updated = append_user_message(history, "цена дома")

    last = updated[-1]

    assert isinstance(last, ToolMessage)
    assert last.content == "цена дома"
    assert last.name == "ask_user"
    assert last.tool_call_id == "call_1"


def test_extract_reply_question() -> None:
    """Вопрос из аргументов ask_user возвращается с awaiting_user=True"""
    reply, awaiting = extract_reply(_ask_user("Какой таргет?"))

    assert reply == "Какой таргет?"
    assert awaiting is True


def test_extract_reply_plain_answer() -> None:
    """Обычный ответ агента возвращается с awaiting_user=False"""
    reply, awaiting = extract_reply(AIMessage(content="Готово"))

    assert reply == "Готово"
    assert awaiting is False


def test_extract_reply_degrades_on_invalid_args() -> None:
    """Некорректные аргументы ask_user дают деградацию к содержимому сообщения"""
    broken = AIMessage(
        content="",
        tool_calls=[{"name": "ask_user", "args": {}, "id": "call_1"}],
    )

    reply, awaiting = extract_reply(broken)

    assert reply == ""
    assert awaiting is False
