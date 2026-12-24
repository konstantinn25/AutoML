"""Локальный запуск профилирования в процессе FastAPI без брокера."""

from automl_db.schemas import ProfileJob
from fastapi import FastAPI
from server.main import create_app
from server.settings import Settings
from worker.profiling import run_profile_job


def create_local_app() -> FastAPI:
    """Использует тот же том и пул БД, что и локальный сервер."""
    settings = Settings()
    if settings.database_url is None:
        raise RuntimeError("Укажите AUTOML_DATABASE_URL для локального запуска")

    def process(job: ProfileJob) -> None:
        database = app.state.container.database

        if database is None or database.factory is None:
            raise RuntimeError("Хранилище не настроено")

        _ = run_profile_job(database.factory, database.storage_root, job)

    app = create_app(settings, enqueue_profile=process)
    return app
