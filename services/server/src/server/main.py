"""Фабрика сервера."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from automl_db.schemas import ProfileJob
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field
from sqlalchemy import Engine

from server.api.auth import router as auth_router
from server.api.chat import router as chat_router
from server.api.configurations import router as configurations_router
from server.api.database import history_router, install_database_error_handlers
from server.api.database import router as data_router
from server.api.dialogs import router as dialogs_router
from server.api.errors import install_dialog_error_handlers
from server.api.forward import router as forward_router
from server.api.stats import install_stats
from server.api.training import router as training_router
from server.auth.accounts import ensure_user
from server.service.container import AppContainer, build_container
from server.settings import Settings
from server.web.router import router as web_router

_STATIC_DIR = Path(__file__).parent / "web" / "static"

_SERVICE_DESCRIPTION = (
    "Сервис автоматической конфигурации ML-пайплайнов "
    "на основе запросов на естественном языке. Обучение табличных моделей AutoGluon Tabular и получение предсказаний."
)


class ServiceInfo(BaseModel):
    """Краткое описание сервиса."""

    name: str = Field(description="Название сервиса")
    version: str = Field(description="Версия сервиса")
    description: str = Field(description="Назначение сервиса")


def _service_version() -> str:
    """Возвращает версию пакета сервиса или 'unknown', если метаданные недоступны"""
    try:
        return version("server")
    except PackageNotFoundError:
        return "unknown"


def _validate_auth_settings(settings: Settings, *, database: bool) -> None:
    """Проверяет наличие обязательных настроек аутентификации."""
    missing = [
        env_name
        for env_name, value in (("AUTOML_JWT_SECRET", settings.jwt_secret),)
        if value is None
    ]

    if not database:
        # Локальный режим: единственный аккаунт задаётся только переменными среды.
        missing += [
            env_name
            for env_name, value in (
                ("AUTOML_AUTH_USERNAME", settings.auth_username),
                ("AUTOML_AUTH_PASSWORD", settings.auth_password),
            )
            if value is None
        ]

    if missing:
        raise KeyError(f"Отсутствуют переменные среды: {', '.join(missing)}")


def create_app(
    settings: Settings | None = None,
    *,
    container: AppContainer | None = None,
    engine: Engine | None = None,
    llm: BaseChatModel | None = None,
    enqueue_profile: Callable[[ProfileJob], None] | None = None,
) -> FastAPI:
    """Собирает API с единым контейнером зависимостей.

    В режиме PostgreSQL контейнер получает хранилища на БД, маршруты данных
    и конфигураций, а при запуске создаёт стартового пользователя из среды.
    В локальном режиме доступны диалог и сессии на хранилищах в памяти.
    """
    container = container or build_container(
        settings or Settings(), engine=engine, llm=llm, enqueue_profile=enqueue_profile
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _validate_auth_settings(
            container.settings, database=container.database is not None
        )
        _ = app
        database = container.database

        if database is not None and database.factory is not None:
            bootstrap = container.settings

            if bootstrap.auth_username and bootstrap.auth_password:
                _ = ensure_user(
                    database.factory,
                    bootstrap.auth_username,
                    bootstrap.auth_password.get_secret_value(),
                )
        try:
            yield
        finally:
            if database is not None:
                database.close()

    app = FastAPI(title="AutoML Server", lifespan=lifespan)
    app.state.container = container

    install_stats(app)
    install_dialog_error_handlers(app)
    install_database_error_handlers(app)

    app.include_router(auth_router, prefix="/api/v1")
    app.include_router(dialogs_router, prefix="/api/v1")
    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(training_router)
    app.include_router(forward_router)
    app.include_router(history_router)
    app.include_router(history_router, prefix="/api/v1", include_in_schema=False)
    app.include_router(web_router)

    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

    if container.database is not None:
        app.include_router(data_router, prefix="/api/v1")
        app.include_router(configurations_router, prefix="/api/v1")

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
