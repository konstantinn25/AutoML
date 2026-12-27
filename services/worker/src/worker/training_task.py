"""Исполнение задания обучения в процессе Celery."""

from functools import lru_cache
from os import getpid
from pathlib import Path

from automl_core.training_queue import TrainingJobMessage
from automl_db.session import DatabaseSettings, make_engine, session_factory
from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from worker.training_pipeline import run_training_job


@lru_cache(maxsize=1)
def _resources(_pid: int) -> tuple[sessionmaker[Session], Path]:
    """Создаёт фабрику сессий при первом обращении в каждом процессе."""
    settings = DatabaseSettings()
    return session_factory(make_engine(settings)), settings.storage_root


def execute_training(job_id: object) -> int | None:
    """Проверяет ID, запускает обучение и ограничивает данные результата Celery."""
    try:
        message = TrainingJobMessage.model_validate({"job_id": job_id})
    except ValidationError:
        raise ValueError("Недопустимый идентификатор запуска.") from None

    try:
        factory, root = _resources(getpid())
        return run_training_job(factory, root, message.job_id)
    except Exception:
        raise RuntimeError("Ошибка выполнения задания обучения.") from None
