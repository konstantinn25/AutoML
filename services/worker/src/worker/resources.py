"""Пул PostgreSQL и корень файлового хранилища одного процесса worker."""

from functools import lru_cache
from pathlib import Path

from automl_db.session import DatabaseSettings, make_engine, session_factory
from sqlalchemy.orm import Session, sessionmaker


@lru_cache(maxsize=1)
def process_resources(_pid: int) -> tuple[sessionmaker[Session], Path]:
    """Создаёт фабрику сессий при первом обращении в каждом процессе."""
    settings = DatabaseSettings()
    return session_factory(make_engine(settings)), settings.storage_root
