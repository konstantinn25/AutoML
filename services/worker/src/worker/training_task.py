"""Исполнение задания обучения в процессе Celery."""

from os import getpid

from automl_core.training_queue import TrainingJobMessage
from pydantic import ValidationError

from worker.resources import process_resources
from worker.training_pipeline import run_training_job


def execute_training(job_id: object) -> int | None:
    """Проверяет ID, запускает обучение и ограничивает данные результата Celery."""
    try:
        message = TrainingJobMessage.model_validate({"job_id": job_id})
    except ValidationError:
        raise ValueError("Недопустимый идентификатор запуска.") from None

    try:
        factory, root = process_resources(getpid())
        return run_training_job(factory, root, message.job_id)
    except Exception:
        raise RuntimeError("Ошибка выполнения задания обучения.") from None
