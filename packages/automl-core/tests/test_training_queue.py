"""Проверка настроек очереди без подключения к Redis."""

import pytest
from automl_core.training_queue import TRAINING_QUEUE, TRAINING_TASK, QueueSettings
from pydantic import ValidationError


def test_queue_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Две логические БД используют один пароль с экранированием."""
    monkeypatch.setenv("AUTOML_REDIS_HOST", "redis")
    monkeypatch.setenv("AUTOML_REDIS_PORT", "6380")
    monkeypatch.setenv("AUTOML_REDIS_PASSWORD", "a@b:/?#")
    settings = QueueSettings(_env_file=None)
    assert "a@b" not in repr(settings)
    options = settings.celery_options()
    base = "redis://:a%40b%3A%2F%3F%23@redis:6380/"
    assert options["broker_url"] == base + "0"
    assert options["result_backend"] == base + "1"
    assert options["task_routes"][TRAINING_TASK]["queue"] == TRAINING_QUEUE
    assert options["accept_content"] == options["result_accept_content"] == ["json"]


@pytest.mark.parametrize(
    ("key", "value"),
    [("HOST", "a/b"), ("PORT", "0"), ("PORT", "65536"), ("PASSWORD", "")],
)
def test_invalid_settings(
    monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    """Неверные параметры отклоняются до первого подключения."""
    monkeypatch.setenv("AUTOML_REDIS_PASSWORD", "temporary")
    monkeypatch.setenv(f"AUTOML_REDIS_{key}", value)
    with pytest.raises(ValidationError) as error:
        QueueSettings(_env_file=None)
    assert error.value.errors()[0]["loc"] == (key.lower(),)
