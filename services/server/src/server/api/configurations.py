"""Подтверждение версий настроек обучения."""

from automl_db import configurations
from fastapi import APIRouter, Depends

from server.api.dependencies import DbSession, Owner
from server.auth.dependencies import get_current_user

router = APIRouter(
    tags=["Конфигурации"],
    dependencies=[Depends(get_current_user)],
    responses={
        401: {"description": "Нужен JWT"},
        404: {"description": "Объект не найден"},
        409: {"description": "Данные не готовы"},
    },
)


@router.post("/configurations/{configuration_id}/confirm", status_code=204)
def confirm(configuration_id: int, owner: Owner, db: DbSession) -> None:
    """Подтверждает одну версию. Отправкой в очередь управляет модуль обучения."""
    configurations.confirm_configuration(db, owner, configuration_id)
