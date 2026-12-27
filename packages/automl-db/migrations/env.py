"""Миграции приложения в транзакции PostgreSQL."""

from alembic import context
from automl_db.models import Base
from automl_db.session import DatabaseSettings, make_engine
from sqlalchemy import Connection


def migrate(connection: Connection | None = None) -> None:
    """Выполняет миграции по подключению или формирует SQL без сервера."""
    context.configure(
        connection=connection,
        url=DatabaseSettings().url() if connection is None else None,
        target_metadata=Base.metadata,
        compare_type=True,
        literal_binds=connection is None,
    )
    with context.begin_transaction():
        context.run_migrations()


def run() -> None:
    """Использует внешнее соединение для изолированных тестов."""
    if context.is_offline_mode():
        migrate()
        return
    connection = context.config.attributes.get("connection")
    if connection is not None:
        migrate(connection)
        return
    engine = make_engine()
    try:
        with engine.connect() as conn:
            migrate(conn)
    finally:
        engine.dispose()


run()
