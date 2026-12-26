"""Общий контракт подключения сервера и исполнителя к очереди обучения."""

from typing import Any
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PREDICTION_TASK = "automl.predict"
PREDICTION_QUEUE = "automl.prediction"
TRAINING_TASK = "automl.train"
TRAINING_QUEUE = "automl.training"


class QueueSettings(BaseSettings):
    """Настройки локального Redis из окружения и корневого .env."""

    model_config = SettingsConfigDict(
        env_prefix="AUTOML_REDIS_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    host: str = Field(
        default="127.0.0.1",
        pattern=r"^[a-zA-Z0-9._-]+$",
        description="IPv4 или имя узла Redis",
    )
    port: int = Field(default=6379, ge=1, le=65535, description="Порт Redis")
    password: SecretStr = Field(min_length=1, description="Пароль Redis")

    def _url(self, database: int) -> str:
        password = quote(self.password.get_secret_value(), safe="")
        return f"redis://:{password}@{self.host}:{self.port}/{database}"

    def celery_options(self) -> dict[str, Any]:
        """Формирует параметры Celery. Словарь содержит секреты и не выводится в лог."""
        return {
            "broker_url": self._url(0),
            "result_backend": self._url(1),
            "accept_content": ["json"],
            "result_accept_content": ["json"],
            "task_serializer": "json",
            "result_serializer": "json",
            "task_default_queue": TRAINING_QUEUE,
            "task_routes": {
                TRAINING_TASK: {"queue": TRAINING_QUEUE},
                PREDICTION_TASK: {"queue": PREDICTION_QUEUE},
            },
            "result_expires": 3600,
            "broker_connection_retry_on_startup": True,
        }


class TrainingJobMessage(BaseModel):
    """Аргументы задачи обучения, передаваемые в Celery."""

    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    job_id: int = Field(
        gt=0, lt=2**63, description="Идентификатор запуска в PostgreSQL"
    )
