"""Локальный запуск профилирования в процессе FastAPI без брокера."""

from automl_db.schemas import ProfileJob
from fastapi import FastAPI
from server.api.database import Database, StorageSettings
from server.main import create_app
from worker.profiling import run_profile_job


def create_local_app() -> FastAPI:
    """Использует тот же том и пул БД, что и локальный сервер."""
    settings = StorageSettings()
    if settings.database_url is None:
        raise RuntimeError("Укажите AUTOML_DATABASE_URL для локального запуска")

    def process(job: ProfileJob) -> None:
        database: Database = app.state.database
        if database.factory is None:
            raise RuntimeError("Хранилище не настроено")
        run_profile_job(database.factory, database.storage_root, job)

    app = create_app(storage_settings=settings, enqueue_profile=process)
    return app
