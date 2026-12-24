"""Заглушка worker: приём конфигураций на запуск обучения.

Целевой сценарий - отправка в очередь (Redis) и асинхронное обучение в
worker; заглушка хранит принятые конфигурации в памяти процесса.
"""

from threading import Lock

from automl_core.worker_payload import WorkerPayload


class WorkerStub:
    """Принимает конфигурации на запуск; точка замены на очередь к worker."""

    _lock: Lock
    _payloads: dict[str, WorkerPayload]

    def __init__(self) -> None:
        """Создаёт пустой реестр принятых конфигураций."""
        self._lock = Lock()
        self._payloads = {}

    def submit(self, dialog_id: str, payload: WorkerPayload) -> None:
        """Принимает конфигурацию сессии; повторный запуск перезаписывает payload."""
        with self._lock:
            self._payloads[dialog_id] = payload.model_copy(deep=True)

    def get(self, dialog_id: str) -> WorkerPayload | None:
        """Возвращает копию принятой конфигурации; None, если запуск не выполнялся."""
        with self._lock:
            payload = self._payloads.get(dialog_id)

            return payload.model_copy(deep=True) if payload is not None else None
