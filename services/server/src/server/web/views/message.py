"""Сообщение в ленте чата."""

from pydantic import BaseModel, Field


class MessageView(BaseModel):
    """Сообщение в ленте чата."""

    role: str = Field(description="Роль отправителя: 'user', 'agent' или 'tool'")
    text: str = Field(description="Текст сообщения")
