"""Пункты меню диалогов из записей хранилища."""

from pydantic import BaseModel, Field

from server.storage.dialogs import DialogRecord, DialogStatus


class DialogView(BaseModel):
    """Пункт списка диалогов в левом меню."""

    id: str = Field(description="Идентификатор диалога")
    title: str = Field(description="Заголовок диалога: имя датасета")
    status: DialogStatus = Field(description="Фаза двухфазного цикла диалога")


def build_dialog_views(records: list[DialogRecord]) -> list[DialogView]:
    """Собирает пункты меню диалогов из записей хранилища."""
    return [
        DialogView(
            id=record.dialog_id,
            title=record.dataset_id,
            status=record.status,
        )
        for record in records
    ]
