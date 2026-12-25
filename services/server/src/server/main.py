"""Фабрика сервера; модель и графы создаются лениво, при первом диалоге."""

import importlib.metadata

from fastapi import FastAPI
from pydantic import BaseModel, Field

from server.api.auth import router as auth_router
from server.api.chat import router as chat_router
from server.api.errors import install_dialog_error_handlers
from server.api.sessions import router as sessions_router
from server.service.container import AppContainer, build_container
from server.settings import Settings

_SERVICE_DESCRIPTION = (
    "Сервис автоматической конфигурации ML-пайплайнов "
    "на основе запросов на естественном языке"
)


class ServiceInfo(BaseModel):
    """Краткое описание сервиса."""

    name: str = Field(description="Название сервиса")
    version: str = Field(description="Версия сервиса")
    description: str = Field(description="Назначение сервиса")


def _service_version() -> str:
    """Возвращает версию пакета сервиса или 'unknown', если метаданные недоступны"""
    try:
        return importlib.metadata.version("server")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _validate_auth_settings(settings: Settings) -> None:
    """Проверяет наличие обязательных настроек JWT-аутентификации"""
    missing = [
        env_name
        for env_name, value in (
            ("AUTOML_JWT_SECRET", settings.jwt_secret),
            ("AUTOML_AUTH_USERNAME", settings.auth_username),
            ("AUTOML_AUTH_PASSWORD", settings.auth_password),
        )
        if value is None
    ]

    if missing:
        raise KeyError(f"Отсутствуют переменные среды: {', '.join(missing)}")


def create_app(
    container: AppContainer | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Собирает API с единым контейнером зависимостей."""
    container = container or build_container(settings or Settings())

    _validate_auth_settings(container.settings)

    app = FastAPI(title="AutoML Server")
    app.state.container = container

    install_dialog_error_handlers(app)

    app.include_router(auth_router, prefix="/api/v1")
    app.include_router(sessions_router, prefix="/api/v1")
    app.include_router(chat_router, prefix="/api/v1")

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Проверка доступности сервиса"""
        return {"status": "ok"}

    @app.get("/info", response_model=ServiceInfo)
    async def info() -> ServiceInfo:
        """Краткое описание сервиса"""
        return ServiceInfo(
            name=app.title,
            version=_service_version(),
            description=_SERVICE_DESCRIPTION,
        )

    return app


app = create_app()
