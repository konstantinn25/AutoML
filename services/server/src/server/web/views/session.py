"""Пункты меню диалогов из записей хранилища сессий."""

from pydantic import BaseModel, Field

from server.storage.sessions import SessionRecord, SessionStatus


class SessionView(BaseModel):
    """Пункт списка диалогов в левом меню."""

    id: str = Field(description="Идентификатор сессии")
    title: str = Field(description="Заголовок диалога: имя датасета")
    status: SessionStatus = Field(description="Фаза двухфазного цикла диалога")


def build_session_views(sessions: list[SessionRecord]) -> list[SessionView]:
    """Собирает пункты меню диалогов из записей хранилища сессий."""
    return [
        SessionView(
            id=record.session_id,
            title=record.dataset_id,
            status=record.status,
        )
        for record in sessions
    ]
