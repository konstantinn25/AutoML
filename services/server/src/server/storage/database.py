"""Ресурсы подключения к PostgreSQL в одном процессе приложения."""

from collections.abc import Callable
from pathlib import Path

from automl_db.schemas import ProfileJob
from automl_db.session import make_engine, session_factory
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from server.settings import Settings


class Database:
    """Пул соединений, общий том и отправитель заданий профилирования."""

    storage_root: Path
    engine: Engine
    owns_engine: bool
    factory: sessionmaker[Session]

    def __init__(self, settings: Settings, engine: Engine | None = None) -> None:
        """Создаёт пул только при настроенном адресе БД; внедрённый engine не закрывает."""
        self.enqueue_profile: Callable[[ProfileJob], None] | None = None
        self.storage_root = settings.storage_root
        self.owns_engine = engine is None

        if engine is None and settings.database_url is None:
            raise RuntimeError("Не указан URL базы данных")

        if engine is not None:
            self.engine = engine
        else:
            self.engine = make_engine(settings)

        self.factory = session_factory(self.engine)

    def close(self) -> None:
        """Освобождает пул."""
        self.engine.dispose()
