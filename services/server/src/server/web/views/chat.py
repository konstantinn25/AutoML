"""Лента чата: разбор истории сообщений в view-модель для шаблонов."""

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from server.agent.chat import extract_reply
from server.agent.tools import INTERRUPTING_TOOLS
from server.web.views.message import MessageView


class ChatView(BaseModel):
    """Состояние ленты чата."""

    messages: list[MessageView] = Field(description="Сообщения диалога по порядку")
    awaiting_user: bool = Field(
        description="True, если агент задал вопрос и ждёт ответа"
    )


def build_chat_view(history: list[AnyMessage]) -> ChatView:
    """
    Собирает ленту чата: видимые сообщения и признак ожидания ответа.
    """
    messages: list[MessageView] = []

    for message in history:
        if isinstance(message, HumanMessage):
            messages.append(
                MessageView(role="user", text=_extract_message_text(message))
            )
        elif isinstance(message, AIMessage):
            text, _ = extract_reply(message)
            if text:
                messages.append(MessageView(role="agent", text=text))
        elif isinstance(message, ToolMessage):
            if message.name in INTERRUPTING_TOOLS:
                text = _extract_message_text(message)
                if text:
                    messages.append(MessageView(role="user", text=text))
            elif message.name:
                messages.append(
                    MessageView(role="tool", text=build_tool_usage_text(message.name))
                )

    _, awaiting_user = extract_reply(history[-1]) if history else ("", False)

    return ChatView(messages=messages, awaiting_user=awaiting_user)


def build_tool_usage_text(name: str) -> str:
    """Строит текст строки об использовании инструмента по истории сообщений."""
    return f"Использован инструмент <<{name}>>"


def _extract_message_text(message: AnyMessage) -> str:
    """Приводит содержимое сообщения к тексту."""
    content = message.content

    return content if isinstance(content, str) else str(content)
