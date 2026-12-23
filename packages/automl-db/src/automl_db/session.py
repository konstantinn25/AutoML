"""Подключение к PostgreSQL без глобальной сессии."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker


class DatabaseSettings(BaseSettings):
    """Единые параметры Alembic, сервера и worker."""

    model_config = SettingsConfigDict(
        env_prefix="AUTOML_", env_file=".env", extra="ignore"
    )
    database_url: SecretStr | None = Field(
        default=None, description="Подключение PostgreSQL"
    )
    storage_root: Path = Field(
        default=Path("/data"), description="Общий корень ключей хранилища"
    )

    def url(self) -> str:
        """Возвращает только поддерживаемый адрес драйвера."""
        if not self.database_url:
            raise RuntimeError("Укажите AUTOML_DATABASE_URL в окружении или .env")
        url = make_url(self.database_url.get_secret_value())
        if url.drivername not in ("postgresql", "postgresql+psycopg"):
            raise ValueError("Ожидается адрес postgresql+psycopg://")
        return url.set(drivername="postgresql+psycopg").render_as_string(
            hide_password=False
        )


def make_engine(settings: DatabaseSettings | None = None) -> Engine:
    """Создаёт пул соединений для одного процесса."""
    return create_engine(
        (settings or DatabaseSettings()).url(), pool_pre_ping=True, hide_parameters=True
    )


def session_factory(engine: Engine) -> sessionmaker[Session]:
    """Используйте factory.begin() на каждую короткую операцию."""
    return sessionmaker(engine, expire_on_commit=False)
