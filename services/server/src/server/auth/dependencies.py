"""FastAPI-зависимости аутентификации."""

from typing import Annotated

from automl_db.models import User
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import ExpiredSignatureError, InvalidTokenError

from server.auth.jwt import decode_token
from server.auth.schemas import UserInfo
from server.service.container import AppContainer

bearer_scheme = HTTPBearer(auto_error=False, description="JWT access-токен")


class UserNotFoundError(LookupError):
    """Пользователь токена отсутствует в Metadata DB."""


def decode_verified_user(token: str, container: AppContainer) -> UserInfo:
    """Проверяет подпись и срок токена, в режиме PostgreSQL - существование пользователя."""
    user = decode_token(token, container.settings)

    database = container.database

    if database is not None:
        with database.factory() as db:
            if db.get(User, user.user_id) is None:
                raise UserNotFoundError(str(user.user_id))

    return user


def get_current_user(
    http_request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> UserInfo:
    """Проверяет JWT, а в режиме PostgreSQL - существование пользователя в БД"""
    if credentials is None:
        raise _unauthorized("Отсутствует Bearer-токен")

    container: AppContainer = http_request.app.state.container

    try:
        return decode_verified_user(credentials.credentials, container)
    except ExpiredSignatureError:
        raise _unauthorized("Срок действия токена истёк") from None
    except InvalidTokenError:
        raise _unauthorized("Некорректный токен") from None
    except UserNotFoundError:
        raise _unauthorized("Пользователь не найден") from None
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Проверка токена не настроена",
        ) from None


def _unauthorized(detail: str) -> HTTPException:
    """Собирает 401 с заголовком WWW-Authenticate"""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )
