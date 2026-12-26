"""Регистрация запуска и публикация задания после фиксации транзакции."""

from uuid import uuid4

from automl_core.training_queue import TRAINING_TASK, TrainingJobMessage
from automl_db import training
from automl_db.schemas import JobReceipt
from celery import Celery
from sqlalchemy.orm import Session, sessionmaker


class DispatchUncertain(RuntimeError):
    """Сервер не получил подтверждения отправки зарегистрированного запуска."""

    def __init__(self, job_id: int, task_id: str) -> None:
        self.job_id = job_id
        self.task_id = task_id
        super().__init__(f"Не удалось подтвердить отправку задания {job_id}.")


def enqueue_training(
    factory: sessionmaker[Session],
    client: Celery,
    *,
    user_id: int,
    configuration_id: int,
    idempotency_key: str,
) -> JobReceipt:
    """Регистрирует запуск и публикует только новое задание."""
    task_id = str(uuid4())
    with factory.begin() as db:
        receipt = training.create_job(
            db, user_id, configuration_id, idempotency_key, celery_task_id=task_id
        )
        message = TrainingJobMessage(job_id=receipt.job_id)

    if not receipt.created:
        return receipt

    _publish(client, message, task_id)
    return receipt


def redispatch_training(
    factory: sessionmaker[Session],
    client: Celery,
    *,
    user_id: int,
    job_id: int,
    expected_task_id: str,
) -> bool:
    """Повторяет отправку после сбоя, если попытка всё ещё актуальна."""
    message = TrainingJobMessage(job_id=job_id)
    task_id = str(uuid4())
    with factory.begin() as db:
        reserved = training.reserve_redispatch(
            db, user_id, message.job_id, expected_task_id, task_id
        )
    if not reserved:
        return False
    _publish(client, message, task_id)
    return True


def _publish(client: Celery, message: TrainingJobMessage, task_id: str) -> None:
    try:
        client.send_task(
            TRAINING_TASK,
            kwargs=message.model_dump(mode="json"),
            task_id=task_id,
            retry=False,
        )
    except Exception as error:
        raise DispatchUncertain(message.job_id, task_id) from error
