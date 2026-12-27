"""Проверка задачи Celery без подключения к Redis и PostgreSQL."""

import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest
from automl_core.training_queue import TRAINING_TASK, TrainingJobMessage
from pydantic import ValidationError
from worker import resources as worker_resources
from worker import training_task


@pytest.mark.parametrize("job_id", [0, -1, True, "1", 1.5, None, 2**63])
def test_bad_id(monkeypatch: pytest.MonkeyPatch, job_id: object) -> None:
    """Неверный ID отклоняется до создания пула подключений."""
    resources = Mock()
    monkeypatch.setattr(training_task, "process_resources", resources)
    with pytest.raises(ValueError, match="Недопустимый"):
        training_task.execute_training(job_id)
    resources.assert_not_called()


def test_extra_argument() -> None:
    """Запрещает передачу параметров датасета через очередь."""
    with pytest.raises(ValidationError):
        TrainingJobMessage.model_validate({"job_id": 1, "path": "train.csv"})


@pytest.mark.parametrize("output", [7, None])
def test_registered_task(monkeypatch: pytest.MonkeyPatch, output: int | None) -> None:
    """Проверяет имя, передачу аргументов и возврат ID модели либо пропуск."""
    monkeypatch.setenv("AUTOML_REDIS_PASSWORD", "temporary")
    app = runpy.run_module("worker.celery_app")["app"]
    factory = Mock()
    root = Path("storage")
    monkeypatch.setattr(
        training_task, "process_resources", Mock(return_value=(factory, root))
    )
    run = Mock(return_value=output)
    monkeypatch.setattr(training_task, "run_training_job", run)
    task = app.tasks[TRAINING_TASK]
    result = task.apply(kwargs=TrainingJobMessage(job_id=42).model_dump(), throw=True)
    assert result.get() == output
    run.assert_called_once_with(factory, root, 42)


def test_safe_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Исключение для backend не содержит исходного сообщения."""
    monkeypatch.setattr(
        training_task, "process_resources", Mock(return_value=(Mock(), Path()))
    )
    monkeypatch.setattr(
        training_task, "run_training_job", Mock(side_effect=RuntimeError("private"))
    )
    with pytest.raises(RuntimeError, match="Ошибка выполнения") as exc:
        training_task.execute_training(9)
    assert "private" not in str(exc.value)


def test_process_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    """Проверяет переиспользование пула только внутри одного процесса."""
    make = Mock()
    monkeypatch.setattr(worker_resources, "make_engine", make)
    monkeypatch.setattr(worker_resources, "DatabaseSettings", Mock())
    monkeypatch.setattr(worker_resources, "session_factory", Mock())
    worker_resources.process_resources.cache_clear()
    try:
        first = worker_resources.process_resources(11)
        assert worker_resources.process_resources(11) is first
        assert make.call_count == 1
        worker_resources.process_resources(12)
        assert make.call_count == 2
    finally:
        worker_resources.process_resources.cache_clear()
