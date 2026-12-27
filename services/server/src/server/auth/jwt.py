"""Выпуск и проверка JWT-токенов доступа к API."""

from datetime import UTC, datetime, timedelta
from typing import Any

import jwt

from server.auth.schemas import UserInfo
from server.settings import Settings


def create_access_token(user_id: int, username: str, settings: Settings) -> str:
    """Выпускает подписанный access-токен с заявленным сроком действия."""
    issued_at = datetime.now(UTC)
    expires_at = issued_at + timedelta(minutes=settings.jwt_expire_minutes)

    if settings.jwt_secret is None:
        raise KeyError("Отсутствует JWT токен")

    return jwt.encode(
        {
            "sub": str(user_id),
            "username": username,
            "iat": issued_at,
            "exp": expires_at,
        },
        settings.jwt_secret.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )


def decode_token(token: str, settings: Settings) -> UserInfo:
    """Проверяет подпись, срок и числовой subject; возвращает пользователя."""
    if settings.jwt_secret is None:
        raise KeyError("Отсутствует JWT токен")

    payload: dict[str, Any] = jwt.decode(
        token,
        settings.jwt_secret.get_secret_value(),
        algorithms=[settings.jwt_algorithm],
    )

    subject = payload.get("sub")

    if not isinstance(subject, str) or not subject.isascii() or not subject.isdecimal():
        raise jwt.InvalidTokenError("sub должен быть числовым идентификатором")

    username = payload.get("username", "")

    return UserInfo(user_id=int(subject), username=str(username))
