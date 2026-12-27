"""Юнит-тесты выпуска и проверки JWT-токенов."""

from datetime import UTC, datetime, timedelta

import jwt
import pytest
from pydantic import SecretStr
from server.auth.jwt import create_access_token, decode_token
from server.settings import Settings

_SECRET = "unit-test-secret-0123456789abcdef0123456789"
_OTHER_SECRET = "foreign-secret-0123456789abcdef0123456789"

_SETTINGS = Settings(
    jwt_secret=SecretStr(_SECRET),
    jwt_algorithm="HS256",
    jwt_expire_minutes=30,
)


def test_roundtrip_returns_user() -> None:
    """Выпущенный токен проходит проверку и возвращает пользователя."""
    token = create_access_token(7, "alice", _SETTINGS)

    user = decode_token(token, _SETTINGS)

    assert user.user_id == 7
    assert user.username == "alice"


def test_decode_rejects_non_numeric_subject() -> None:
    """Subject без числового идентификатора пользователя отклоняется."""
    token = jwt.encode(
        {"sub": "alice", "exp": datetime.now(UTC) + timedelta(minutes=1)},
        _SECRET,
        algorithm="HS256",
    )

    with pytest.raises(jwt.InvalidTokenError):
        _ = decode_token(token, _SETTINGS)


def test_decode_rejects_expired_token() -> None:
    """Токен с истёкшим сроком действия отклоняется."""
    token = jwt.encode(
        {"sub": "1", "exp": datetime.now(UTC) - timedelta(minutes=1)},
        _SECRET,
        algorithm="HS256",
    )

    with pytest.raises(jwt.ExpiredSignatureError):
        _ = decode_token(token, _SETTINGS)


def test_decode_rejects_foreign_signature() -> None:
    """Токен, подписанный другим секретом, отклоняется."""
    token = jwt.encode(
        {"sub": "1", "exp": datetime.now(UTC) + timedelta(minutes=1)},
        _OTHER_SECRET,
        algorithm="HS256",
    )

    with pytest.raises(jwt.InvalidTokenError):
        _ = decode_token(token, _SETTINGS)
