"""Endpoint создания сессий диалога."""

from fastapi import APIRouter, Depends

from server.api.dependencies import Container, CurrentUser
from server.auth.dependencies import get_current_user
from server.storage.sessions import SessionRecord

router = APIRouter(dependencies=[Depends(get_current_user)])


@router.post(
    "/datasets/{dataset_id}/sessions",
    response_model=SessionRecord,
)
async def create_session(
    dataset_id: str,
    container: Container,
    user: CurrentUser,
) -> SessionRecord:
    """Создаёт или возвращает единственную сессию пары (пользователь, датасет)."""
    return container.dialog.start_session(user.user_id, dataset_id)
