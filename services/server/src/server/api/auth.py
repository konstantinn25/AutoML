"""Endpoint выпуска JWT-токенов."""

from secrets import compare_digest

from fastapi import APIRouter, HTTPException, status

from server.api.dependencies import Container
from server.auth.jwt import create_access_token
from server.auth.schemas import AccessToken, TokenRequest

router = APIRouter()


@router.post("/token", response_model=AccessToken)
async def token(request: TokenRequest, container: Container) -> AccessToken:
    """Выпускает access-токен при совпадении учётных данных"""
    settings = container.settings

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

    # Заглушка до Metadata DB: у сервисного аккаунта user_id совпадает с именем.
    return AccessToken(
        access_token=create_access_token(request.username, request.username, settings)
    )
