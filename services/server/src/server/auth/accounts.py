"""Учётные записи в PostgreSQL."""

from automl_db.chats import create_user, get_user_by_login
from sqlalchemy.orm import Session, sessionmaker

from server.auth.passwords import hash_password


def ensure_user(factory: sessionmaker[Session], login: str, password: str) -> int:
    """Создаёт стартового пользователя при запуске; существующий не изменяется."""
    with factory.begin() as db:
        user = get_user_by_login(db, login)

        if user is not None:
            return user.id

        return create_user(db, login, hash_password(password))
