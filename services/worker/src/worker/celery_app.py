"""Точка входа Celery для локального исполнителя обучения и предсказаний."""

from automl_core.training_queue import PREDICTION_TASK, TRAINING_TASK, QueueSettings
from celery import Celery

from worker.prediction_task import execute_prediction
from worker.training_task import execute_training

app = Celery("automl_worker", set_as_current=False)
app.conf.update(
    **QueueSettings().celery_options(),
    worker_pool="solo",
    worker_concurrency=1,
    worker_prefetch_multiplier=1,
)

app.task(name=TRAINING_TASK, shared=False, lazy=False)(execute_training)
app.task(name=PREDICTION_TASK, shared=False, lazy=False)(execute_prediction)
