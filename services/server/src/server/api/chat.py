"""Endpoints диалога с агентом."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from server.api.dependencies import (
    Container,
    CurrentUser,
    OptionalDbFactory,
    OptionalDbSession,
)
from server.auth.dependencies import get_current_user
from server.service.dialog import TurnResult
from server.storage.dialogs import DialogRecord

router = APIRouter(
    dependencies=[Depends(get_current_user)],
    responses={
        401: {"description": "Нужен JWT"},
        403: {"description": "Диалог принадлежит другому пользователю"},
        404: {"description": "Диалог или датасет не найдены"},
        409: {"description": "Диалог изменён параллельным запросом"},
    },
)


class ChatRequest(BaseModel):
    """Запрос на ход диалога с агентом в рамках существующего диалога."""

    dialog_id: str = Field(
        min_length=1,
        description="Идентификатор диалога, созданного для пары (пользователь, датасет)",
    )
    message: str = Field(min_length=1, description="Сообщение пользователя")


@router.post("/chat", response_model=TurnResult, response_model_exclude_none=True)
async def chat(
    request: ChatRequest,
    container: Container,
    user: CurrentUser,
    factory: OptionalDbFactory,
) -> TurnResult:
    """Проводит один ход диалога с агентом от имени владельца диалога."""
    return await container.dialog_service.run_turn(
        factory, request.dialog_id, user.user_id, request.message
    )


@router.post("/chat/{dialog_id}/confirm-task", response_model=DialogRecord)
async def confirm_task(
    dialog_id: str,
    container: Container,
    user: CurrentUser,
    factory: OptionalDbFactory,
) -> DialogRecord:
    """Подтверждает постановку задачи и запускает подготовку train."""
    return await container.dialog_service.confirm_task(factory, dialog_id, user.user_id)


@router.post("/chat/{dialog_id}/launch-training", response_model=DialogRecord)
def launch_training(
    dialog_id: str,
    container: Container,
    user: CurrentUser,
    db: OptionalDbSession,
) -> DialogRecord:
    """Отправляет согласованную конфигурацию в worker; заглушка запуска обучения."""
    return container.dialog_service.launch_training(db, dialog_id, user.user_id)
