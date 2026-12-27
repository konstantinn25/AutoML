"""Юнит-тесты хеширования паролей."""

import pytest
from server.auth.passwords import hash_password, verify_password


def test_hash_and_verify_roundtrip() -> None:
    """Верный пароль проходит проверку сохранённого хеша"""
    stored = hash_password("пароль-123")

    assert stored.startswith("pbkdf2_sha256$")
    assert verify_password("пароль-123", stored)


def test_verify_rejects_wrong_password() -> None:
    """Неверный пароль отклоняется"""
    stored = hash_password("пароль-123")

    assert not verify_password("другой", stored)


def test_hash_is_salted() -> None:
    """Один и тот же пароль даёт разные хеши благодаря случайной соли"""
    first = hash_password("secret")
    second = hash_password("secret")

    assert first != second


@pytest.mark.parametrize(
    "stored",
    ["", "plaintext", "md5$1$ab$cd", "pbkdf2_sha256$abc$zz$ff"],
)
def test_verify_rejects_malformed_hash(stored: str) -> None:
    """Повреждённый хеш не проходит проверку и не вызывает исключение"""
    assert not verify_password("secret", stored)
