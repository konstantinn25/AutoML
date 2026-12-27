"""Контракт между клиентом очереди и исполнителем."""

import runpy

import pytest
from automl_core.training_queue import (
    PREDICTION_QUEUE,
    PREDICTION_TASK,
    TRAINING_QUEUE,
    TRAINING_TASK,
)
from server.celery_client import create_celery_client


def test_celery_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Сверяет фактические параметры Celery без подключения к брокеру."""
    monkeypatch.setenv("AUTOML_REDIS_PASSWORD", "temporary")
    app = runpy.run_module("worker.celery_app")["app"]

    with create_celery_client() as client:
        for key in (
            "broker_url",
            "result_backend",
            "task_routes",
            "task_default_queue",
        ):
            assert client.conf[key] == app.conf[key]
        route = client.amqp.router.route({}, TRAINING_TASK)
        assert route["queue"].name == TRAINING_QUEUE
        assert (
            client.amqp.router.route({}, PREDICTION_TASK)["queue"].name
            == PREDICTION_QUEUE
        )
        assert client.conf.task_serializer == app.conf.result_serializer == "json"
        assert app.conf.result_expires == 3600
        assert app.conf.worker_pool == "solo"
        assert app.conf.worker_concurrency == app.conf.worker_prefetch_multiplier == 1
