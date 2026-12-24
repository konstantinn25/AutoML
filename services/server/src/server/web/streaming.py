"""Потоковая передача хода диалога в веб-интерфейс."""

import html
from asyncio import Queue, create_task
from collections.abc import AsyncIterator
from typing import Final

from server.agent.tool_events import (
    ToolUsageEvent,
    build_tool_usage_text,
)
from server.service.container import AppContainer
from server.service.dialog import TurnResult
from server.service.errors import DialogError
from server.web.templating import templates
from server.web.views.config import ConfigView, build_config_view
from server.web.views.confirmation import ConfirmationView, build_confirmation_view
from server.web.views.session import SessionView, build_session_views

_MENU_TEMPLATE: Final = "partials/session_list_oob.html"
_CONFIRM_TEMPLATE: Final = "partials/confirm_block.html"
_CONFIG_TEMPLATE: Final = "partials/config_block.html"

FRAGMENT_SEPARATOR: Final = "<!--fragment-->"


def escape_text(text: str) -> str:
    """Экранирует текст для безопасной вставки в HTML."""
    return html.escape(text, quote=False)


def render_tool_usage(event: ToolUsageEvent) -> str:
    """Серая строка об использовании инструмента; ошибки тула видны пользователю."""
    return f'<div class="tool-note">{escape_text(build_tool_usage_text(event))}</div>'


def render_agent_message(text: str) -> str:
    """Итоговый абзац агента: вопрос из тула ask_user или финальный ответ."""
    return (
        '<article class="message message--agent">'
        '<div class="message-role">Агент</div>'
        f'<div class="message-text">{escape_text(text)}</div>'
        "</article>"
    )


def render_turn_end() -> str:
    """Скрытый маркер конца хода: скрывает «Думаю...», если ответа не оказалось."""
    return '<div class="turn-end" hidden></div>'


def render_awaiting_note() -> str:
    """Примечание о том, что агент ждёт ответа пользователя."""
    return '<div class="chat-note">Агент ждёт вашего ответа.</div>'


def render_error_note(text: str) -> str:
    """Плашка ошибки сервиса диалога в ленте."""
    return f'<div class="chat-error">{escape_text(text)}</div>'


def render_confirmation(session_id: str, confirmation: ConfirmationView) -> str:
    """Блок подтверждения постановки задачи из общего шаблона."""
    return templates.get_template(_CONFIRM_TEMPLATE).render(
        session_id=session_id,
        confirmation=confirmation,
    )


def render_config_panel(session_id: str, config_panel: ConfigView) -> str:
    """Панель конфигурации с запуском обучения из общего шаблона."""
    return templates.get_template(_CONFIG_TEMPLATE).render(
        session_id=session_id,
        config_panel=config_panel,
    )


def render_session_menu(sessions: list[SessionView], session_id: str) -> str:
    """Меню диалогов для внеочередной замены (OOB) после хода."""
    return templates.get_template(_MENU_TEMPLATE).render(
        sessions=sessions,
        session_id=session_id,
    )


async def stream_chat_turn(
    container: AppContainer,
    session_id: str,
    user_id: str,
    message: str,
) -> AsyncIterator[str]:
    """
    Проводит ход диалога через ``DialogService``, отдавая HTML кусками.

    Сообщение пользователя и строку «Думаю...» рисует клиент до запроса.
    События тулов приходят подписчиком ``on_tool_event`` и переносятся
    в поток через очередь по мере исполнения; итоговый текст приходит
    в конце хода - как вопрос из аргументов тула ``ask_user``. После хода
    отдаются блок подтверждения постановки и обновлённое меню (OOB).
    """
    queue: Queue[str | None] = Queue()

    async def on_tool_event(event: ToolUsageEvent) -> None:
        """Кладёт строку тула в поток в момент исполнения."""
        queue.put_nowait(render_tool_usage(event))

    async def run_turn() -> TurnResult:
        """Проводит ход; при любом исходе кладёт маркер конца в очередь."""
        try:
            return await container.dialog.run_turn(
                session_id, user_id, message, on_tool_event=on_tool_event
            )
        finally:
            # маркер: все события тулов доставлены
            queue.put_nowait(None)

    turn_task = create_task(run_turn())

    while True:
        chunk = await queue.get()
        if chunk is None:
            break

        yield _frame(chunk)

    try:
        result = await turn_task
    except DialogError as error:
        yield _frame(render_error_note(str(error)))
        return

    if result.reply:
        yield _frame(render_agent_message(result.reply))
    else:
        yield _frame(render_turn_end())

    if result.awaiting_user:
        yield _frame(render_awaiting_note())

    if result.task is not None:
        yield _frame(
            render_confirmation(session_id, build_confirmation_view(result.task))
        )

    if result.config is not None:
        yield _frame(render_config_panel(session_id, build_config_view(result.config)))

    yield _frame(
        render_session_menu(
            build_session_views(container.sessions.list_for_user(user_id)),
            session_id,
        )
    )


def _frame(fragment: str) -> str:
    """Завершает фрагмент разделителем для клиентского разделения потока."""
    return fragment + FRAGMENT_SEPARATOR
