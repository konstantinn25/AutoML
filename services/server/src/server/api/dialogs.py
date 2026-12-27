"""Endpoint создания сессий диалога."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from server.api.dependencies import Container, CurrentUser, OptionalDbSession
from server.auth.dependencies import get_current_user
from server.storage.dialogs import DialogRecord

router = APIRouter(
    dependencies=[Depends(get_current_user)],
    responses={
        401: {"description": "Нужен JWT"},
        404: {"description": "Датасет не найден"},
        409: {"description": "Профиль или разбиение не готовы"},
    },
)


@router.post(
    "/datasets/{dataset_id}/dialogs",
    response_model=DialogRecord,
)
async def create_dialog(
    dataset_id: str,
    container: Container,
    user: CurrentUser,
    db: OptionalDbSession,
    split_id: Annotated[int | None, Query(gt=0)] = None,
) -> DialogRecord:
    """Создаёт или возвращает единственную сессию пары (пользователь, датасет)."""
    return container.dialog_service.start_dialog_session(
        db, user.user_id, dataset_id, split_id=split_id
    )
