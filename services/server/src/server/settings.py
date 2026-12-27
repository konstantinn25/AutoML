"""Настройки приложения."""

from automl_db.session import DatabaseSettings
from pydantic import Field, SecretStr


class Settings(DatabaseSettings):
    """Настройки приложения"""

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

    dataset_data_path: str | None = Field(
        default=None,
        description=(
            "Путь к CSV/ZIP исходного датасета для регистрации при старте; "
            "только локальный режим без PostgreSQL"
        ),
    )

    dataset_owner_id: int = Field(
        default=1,
        ge=0,
        description=(
            "Владелец датасетов, зарегистрированных из настроек локального режима; "
            "в режиме PostgreSQL владельца определяет проверенный JWT"
        ),
    )

    dataset_facts_path: str | None = Field(
        default=None,
        description="JSON подготовленных фактов для отладочного режима CLI (--facts)",
    )

    uploads_dir: str | None = Field(
        default=None,
        description=(
            "Каталог для загруженных через веб-интерфейс файлов датасетов; "
            "по умолчанию - временный каталог системы."
        ),
    )

    jwt_secret: SecretStr | None = Field(
        default=None,
        description=(
            "Секрет подписи JWT-токенов доступа к API; для HS256 не короче 32 байт."
        ),
    )

    jwt_algorithm: str = Field(
        default="HS256",
        description="Алгоритм подписи JWT-токенов",
    )

    jwt_expire_minutes: int = Field(
        default=30,
        ge=1,
        description="Время жизни access-токена в минутах",
    )

    auth_username: str | None = Field(
        default=None,
        description=(
            "Логин стартового аккаунта; в локальном режиме используется для "
            "проверки токена, в режиме PostgreSQL создаётся при запуске"
        ),
    )

    auth_password: SecretStr | None = Field(
        default=None,
        description="Пароль стартового аккаунта",
    )
