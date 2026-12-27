"""Endpoint выпуска JWT-токенов."""

from secrets import compare_digest

from automl_db import chats
from fastapi import APIRouter, HTTPException, status

from server.api.dependencies import Container
from server.auth.jwt import create_access_token
from server.auth.passwords import verify_password
from server.auth.schemas import AccessToken, TokenRequest

router = APIRouter()


@router.post("/token", response_model=AccessToken)
async def token(request: TokenRequest, container: Container) -> AccessToken:
    """Выпускает access-токен при совпадении учётных данных"""
    settings = container.settings
    database = container.database

    if database is not None and database.factory is not None:
        # Режим PostgreSQL: пароль сверяется с хешем учётной записи в БД.
        with database.factory() as db:
            user = chats.get_user_by_login(db, request.username)

        if user is None or not verify_password(
            request.password.get_secret_value(), user.password_hash
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Неверные учётные данные",
                headers={"WWW-Authenticate": "Bearer"},
            )

        user_id = user.id
    else:
        # Локальный режим: единственный сервисный аккаунт из переменных среды.
        if (
            settings.auth_username is None
            or settings.auth_password is None
            or request.username != settings.auth_username
            or not compare_digest(
                request.password.get_secret_value(),
                settings.auth_password.get_secret_value(),
            )
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Неверные учётные данные",
                headers={"WWW-Authenticate": "Bearer"},
            )

        user_id = settings.dataset_owner_id

    return AccessToken(
        access_token=create_access_token(user_id, request.username, settings)
    )
