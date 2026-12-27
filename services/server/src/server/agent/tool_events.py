"""
События исполнения тулов для живой выдачи.

Тулы остаются чистыми функциями без побочных эффектов: прогресс публикуется
в поток графа кастомными событиями на границе исполнения, а отображения
читают их из того же потока, что и состояние.
"""

from collections.abc import Awaitable, Callable
from typing import Literal

from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field


class ToolUsageEvent(BaseModel):
    """Факт исполнения тула; аргументы и результаты в событие не попадают."""

    type: Literal["tool_usage"] = "tool_usage"
    name: str = Field(min_length=1, description="Имя исполненного тула")
    status: Literal["ok", "error"] = Field(description="Итог исполнения тула")
    error: str | None = Field(description="Ошибка при выполнении тула")


ToolEventCallback = Callable[[ToolUsageEvent], Awaitable[None]]
"""Подписчик на события тулов; вызывается в момент исполнения, а не в конце хода."""


def emit_tool_usage(
    name: str, status: Literal["ok", "error"], error: str | None
) -> None:
    """Публикует событие в поток графа; вне потокового контекста молча пропускает."""
    try:
        writer = get_stream_writer()
    except RuntimeError:
        return

    writer(
        ToolUsageEvent(name=name, status=status, error=error).model_dump(mode="json")
    )


def build_tool_usage_text(event: ToolUsageEvent) -> str:
    """Собирает текст об использовании инструмента."""
    if event.error is not None:
        return f"Произошла ошибка при использовании инструмента {event.name}: {event.error}"

    return f"Использован инструмент <<{event.name}>>"
