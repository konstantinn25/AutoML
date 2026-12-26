"""Клиент очереди обучения без импорта worker и библиотек AutoGluon."""

from automl_core.training_queue import QueueSettings
from celery import Celery


def create_celery_client() -> Celery:
    """Создаёт клиент при первом обращении вызывающего кода к очереди."""
    client = Celery("automl_server", set_as_current=False)
    client.conf.update(QueueSettings().celery_options())
    return client
