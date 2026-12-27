"""Чистые функции обработки истории сообщений агента."""

from automl_core.task_definition import TaskDefinition
from automl_core.training_request import TrainingRequest
from automl_core.worker_payload import WorkerPayload
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from server.agent.tools import INTERRUPTING_TOOLS


def is_interrupt_pending(messages: list[AnyMessage]) -> bool:
    """Определяет, завершён ли предыдущий ход прерывающим тулом без ответа."""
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
            return [
                *messages,
                ToolMessage(
                    content=text, tool_call_id=tool_call["id"], name=tool_call["name"]
                ),
            ]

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
        args = next(
            call["args"]
            for call in last.tool_calls
            if call["name"] in INTERRUPTING_TOOLS
        )
        question = args.get("question")

        if isinstance(question, str) and question:
            return question, True

    content = last.content if isinstance(last.content, str) else str(last.content)

    return content, False


def extract_worker_payload(messages: list[AnyMessage]) -> WorkerPayload | None:
    """Возвращает последний подтверждённый payload вне контекста модели."""
    for message in reversed(messages):
        if (
            isinstance(message, ToolMessage)
            and message.name == "submit_config"
            and message.artifact is not None
        ):
            return WorkerPayload.model_validate(message.artifact)

    return None


def extract_task_definition(messages: list[AnyMessage]) -> TaskDefinition | None:
    """Возвращает последнюю проверенную постановку задачи вне контекста модели."""
    for message in reversed(messages):
        if (
            isinstance(message, ToolMessage)
            and message.name == "submit_task"
            and message.artifact is not None
        ):
            return TaskDefinition.model_validate(message.artifact)

    return None


def extract_training_request(messages: list[AnyMessage]) -> TrainingRequest | None:
    """Возвращает подтверждённый запрос обучения из вызова submit_config хода."""
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue

        for call in reversed(message.tool_calls):
            if call["name"] != "submit_config":
                continue
            try:
                return TrainingRequest.model_validate(call["args"])
            except ValidationError:
                return None

    return None
