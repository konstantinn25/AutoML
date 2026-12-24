"""FastAPI-зависимости аутентификации."""

from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from server.auth.jwt import decode_token
from server.auth.schemas import UserInfo
from server.settings import Settings

bearer_scheme = HTTPBearer(auto_error=False, description="JWT access-токен")


def get_current_user(
    http_request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> UserInfo:
    """Проверяет JWT из заголовка Authorization и возвращает пользователя"""
    if credentials is None:
        raise _unauthorized("Отсутствует Bearer-токен")

    settings: Settings = http_request.app.state.container.settings

    try:
        return decode_token(credentials.credentials, settings)
    except jwt.ExpiredSignatureError:
        raise _unauthorized("Срок действия токена истёк") from None
    except jwt.InvalidTokenError:
        raise _unauthorized("Некорректный токен") from None


def _unauthorized(detail: str) -> HTTPException:
    """Собирает 401 с заголовком WWW-Authenticate"""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )
