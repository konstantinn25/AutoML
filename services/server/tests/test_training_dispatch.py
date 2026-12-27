"""Проверки границы между транзакцией сервера и отправкой сообщения."""

from unittest.mock import MagicMock, Mock
from uuid import UUID

import pytest
from automl_core.training_queue import TRAINING_TASK
from automl_db import training
from automl_db.schemas import JobReceipt
from server.training_dispatch import DispatchUncertain, enqueue_training


def _send(factory: MagicMock, client: Mock) -> JobReceipt:
    return enqueue_training(
        factory, client, user_id=1, configuration_id=2, idempotency_key="demo"
    )


@pytest.mark.parametrize("created", [True, False])
def test_dispatch_once(monkeypatch: pytest.MonkeyPatch, created: bool) -> None:
    """Сверяет ID задачи и состав сообщения при первом и повторном запросах."""
    factory, client = MagicMock(), Mock()
    receipt = JobReceipt(job_id=42, created=created)
    create = Mock(return_value=receipt)
    monkeypatch.setattr(training, "create_job", create)
    assert _send(factory, client) == receipt
    if not created:
        client.send_task.assert_not_called()
        return
    task_id = create.call_args.kwargs["celery_task_id"]
    assert UUID(task_id).version == 4
    client.send_task.assert_called_once_with(
        TRAINING_TASK, kwargs={"job_id": 42}, task_id=task_id, retry=False
    )


def test_commit_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Не публикует задание, если выход из транзакции завершился ошибкой."""
    factory, client = MagicMock(), Mock()
    factory.begin.return_value.__exit__.side_effect = RuntimeError("commit")
    monkeypatch.setattr(
        training, "create_job", Mock(return_value=JobReceipt(job_id=42, created=True))
    )
    with pytest.raises(RuntimeError, match="commit"):
        _send(factory, client)
    client.send_task.assert_not_called()


def test_uncertain_delivery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Таймаут не переводит потенциально доставленное задание в failed."""
    factory, client = MagicMock(), Mock()
    client.send_task.side_effect = TimeoutError("timeout")
    fail = Mock()
    monkeypatch.setattr(training, "fail_job", fail)
    monkeypatch.setattr(
        training, "create_job", Mock(return_value=JobReceipt(job_id=42, created=True))
    )
    with pytest.raises(DispatchUncertain) as caught:
        _send(factory, client)
    assert caught.value.job_id == 42
    fail.assert_not_called()
