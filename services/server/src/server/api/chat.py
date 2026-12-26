"""Endpoints диалога с агентом."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from server.api.dependencies import Container, CurrentUser
from server.auth.dependencies import get_current_user
from server.service.dialog import TurnResult
from server.storage.sessions import SessionRecord

router = APIRouter(dependencies=[Depends(get_current_user)])


class ChatRequest(BaseModel):
    """Запрос на ход диалога с агентом в рамках существующей сессии."""

    session_id: str = Field(
        min_length=1,
        description="Идентификатор сессии, созданной для пары (пользователь, датасет)",
    )
    message: str = Field(min_length=1, description="Сообщение пользователя")


@router.post("/chat", response_model=TurnResult, response_model_exclude_none=True)
async def chat(
    request: ChatRequest, container: Container, user: CurrentUser
) -> TurnResult:
    """Проводит один ход диалога с агентом от имени владельца сессии."""
    return await container.dialog.run_turn(
        request.session_id, user.user_id, request.message
    )


@router.post("/chat/{session_id}/confirm-task", response_model=SessionRecord)
async def confirm_task(
    session_id: str,
    container: Container,
    user: CurrentUser,
) -> SessionRecord:
    """Подтверждает постановку задачи и запускает подготовку train."""
    return await container.dialog.confirm_task(session_id, user.user_id)


@router.post("/chat/{session_id}/launch-training", response_model=SessionRecord)
async def launch_training(
    session_id: str,
    container: Container,
    user: CurrentUser,
) -> SessionRecord:
    """Отправляет согласованную конфигурацию в worker; заглушка запуска обучения."""
    return container.dialog.launch_training(session_id, user.user_id)
