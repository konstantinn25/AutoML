from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from server.agent.tools import INTERRUPTING_TOOLS
from server.config.config import AutoGluonConfig


def is_interrupt_pending(messages: list[AnyMessage]) -> bool:
    """Определяет, завершён ли предыдущий ход прерывающим тулом без ответа"""
    if not messages:
        return False

    last = messages[-1]

    return isinstance(last, AIMessage) and any(
        call["name"] in INTERRUPTING_TOOLS for call in last.tool_calls
    )


def append_user_message(messages: list[AnyMessage], text: str) -> list[AnyMessage]:
    """
    Добавляет сообщение пользователя в историю.

    Если агент задал вопрос тулом ``ask_user``,
    ответ пользователя становится результатом тула (``ToolMessage``),
    иначе - обычным сообщением (``HumanMessage``).
    Это сохраняет историю валидной для провайдера.
    """
    if is_interrupt_pending(messages):
        last = messages[-1]

        if isinstance(last, AIMessage) and last.tool_calls:
            tool_call = last.tool_calls[0]
            return [*messages, ToolMessage(content=text, tool_call_id=tool_call["id"])]

    return [*messages, HumanMessage(content=text)]


def extract_reply(last: AnyMessage) -> tuple[str, bool]:
    """
    Извлекает из финального сообщения графа текст ответа и признак ожидания.

    Возвращает пару ``(текст, awaiting_user)``.
    Для прерывающего тула текстом является вопрос из аргументов;
    при некорректных аргументах происходит деградация к содержимому сообщения с ``awaiting_user=False``.
    """
    if (
        isinstance(last, AIMessage)
        and last.tool_calls
        and any(call["name"] in INTERRUPTING_TOOLS for call in last.tool_calls)
    ):
        args = last.tool_calls[0]["args"]
        question = args.get("question")

        if isinstance(question, str) and question:
            return question, True

    content = last.content if isinstance(last.content, str) else str(last.content)

    return content, False


def extract_config(messages: list[AnyMessage]) -> AutoGluonConfig | None:
    """
    Извлекает последнюю подтверждённую конфигурацию AutoGluon из истории.

    Конфигурацией считается JSON-содержимое ``ToolMessage`` тула ``submit_config``.
    При отсутствии тула в истории или повреждённом JSON возвращается ``None``.
    """
    for message in reversed(messages):
        if isinstance(message, ToolMessage) and message.name == "submit_config":
            try:
                return AutoGluonConfig.model_validate_json(str(message.content))
            except ValidationError:
                return None

    return None
