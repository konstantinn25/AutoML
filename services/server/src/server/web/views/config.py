"""Панель конфигурации обучения, ожидающей запуска."""

import json
from typing import Any

from automl_core.worker_payload import WorkerPayload
from pydantic import BaseModel, Field


class ConfigFieldView(BaseModel):
    """Параметр конфигурации обучения для отображения в панели."""

    name: str = Field(description="Имя параметра конфигурации")
    value: str = Field(description="Строковое значение; словари и списки - JSON")


class ConfigView(BaseModel):
    """Конфигурация обучения, ожидающая запуска."""

    fields: list[ConfigFieldView] = Field(
        description="Параметры конфигурации в порядке схемы payload"
    )


def build_config_view(payload: WorkerPayload) -> ConfigView:
    """Собирает панель из конфигурации обучения."""
    return ConfigView(
        fields=[
            ConfigFieldView(name=name, value=_as_text(value))
            for name, value in payload.config.items()
        ]
    )


def _as_text(value: Any) -> str:
    """Скаляры - как строки; словари и списки - форматированный JSON."""
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False, indent=2)

    return str(value)
