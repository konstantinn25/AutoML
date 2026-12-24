"""FastAPI-зависимости аутентификации."""

from typing import Annotated

import jwt
from automl_db.models import User
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from server.auth.jwt import decode_token
from server.auth.schemas import UserInfo
from server.service.container import AppContainer

bearer_scheme = HTTPBearer(auto_error=False, description="JWT access-токен")


def get_current_user(
    http_request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> UserInfo:
    """Проверяет JWT, а в режиме PostgreSQL - существование пользователя в БД"""
    if credentials is None:
        raise _unauthorized("Отсутствует Bearer-токен")

    container: AppContainer = http_request.app.state.container

    try:
        user = decode_token(credentials.credentials, container.settings)
    except jwt.ExpiredSignatureError:
        raise _unauthorized("Срок действия токена истёк") from None
    except jwt.InvalidTokenError:
        raise _unauthorized("Некорректный токен") from None
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Проверка токена не настроена",
        ) from None

    database = container.database

    if database is not None and database.factory is not None:
        with database.factory() as db:
            if db.get(User, user.user_id) is None:
                raise _unauthorized("Пользователь не найден")

    return user


def _unauthorized(detail: str) -> HTTPException:
    """Собирает 401 с заголовком WWW-Authenticate"""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )
