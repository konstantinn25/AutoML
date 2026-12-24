"""Хеширование паролей пользователей PBKDF2-HMAC-SHA256."""

import hashlib
import secrets

_ITERATIONS = 240_000
_ALGORITHM = "pbkdf2_sha256"
_SALT_BYTES = 16


def hash_password(password: str) -> str:
    """Возвращает сохраняемый хеш в формате 'алгоритм$итерации$соль$хеш'."""
    salt = secrets.token_hex(_SALT_BYTES)

    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), _ITERATIONS
    )

    return f"{_ALGORITHM}${_ITERATIONS}${salt}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Сверяет пароль с сохранённым хешем."""
    parts = stored.split("$")

    if len(parts) != 4 or parts[0] != _ALGORITHM:
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)

    return secrets.compare_digest(actual, expected)
