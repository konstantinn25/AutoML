from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки приложения"""

    model_config = SettingsConfigDict(
        env_prefix="AUTOML_", env_file=".env", extra="ignore"
    )

    llm_model: str | None = Field(
        default=None,
        description="Строка модели для init_chat_model в формате '<провайдер>:<модель>'",
    )

    llm_api_key: SecretStr | None = Field(
        default=None,
        description="Ключ LLM-провайдера; если не задан, провайдер читает свою переменную окружения",
    )

    llm_base_url: str | None = Field(
        default=None,
        description="Базовый URL OpenAI-совместимого endpoint",
    )

    agent_max_iterations: int = Field(
        default=8,
        ge=1,
        description="Лимит шагов цикла агента за один ход диалога",
    )

    dataset_facts_path: str | None = Field(
        default=None,
        description="Локальный JSON подготовленных фактов (временно)",
    )
