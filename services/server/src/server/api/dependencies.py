"""Общие FastAPI-зависимости endpoints."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session, sessionmaker

from server.auth.dependencies import get_current_user
from server.auth.schemas import UserInfo
from server.service.container import AppContainer
from server.service.dialog import DialogFactory
from server.storage.database import Database


def get_container(http_request: Request) -> AppContainer:
    """Возвращает составной корень приложения."""
    container: AppContainer = http_request.app.state.container
    return container


Container = Annotated[AppContainer, Depends(get_container)]
CurrentUser = Annotated[UserInfo, Depends(get_current_user)]


def get_database(http_request: Request) -> Database:
    """Не допускает обращения к данным в отсутствие PostgreSQL."""
    database: Database | None = http_request.app.state.container.database

    if database is None:
        raise HTTPException(503, "Хранилище не настроено")

    return database


def get_db_factory(http_request: Request) -> sessionmaker[Session]:
    """Возвращает фабрику коротких транзакций приложения."""
    return get_database(http_request).factory


def get_session(request: Request) -> Iterator[Session]:
    """Фиксирует запись при успехе и откатывает при исключении."""
    with get_db_factory(request).begin() as db:
        yield db


def get_optional_db_factory(http_request: Request) -> DialogFactory:
    """Фабрика транзакций PostgreSQL; None в локальном режиме без БД."""
    database: Database | None = http_request.app.state.container.database

    if database is None:
        return None

    return database.factory


def get_optional_session(request: Request) -> Iterator[Session | None]:
    """Транзакция режима PostgreSQL; локальному режиму передаёт None."""
    factory = get_optional_db_factory(request)

    if factory is None:
        yield None
        return

    with factory.begin() as db:
        yield db


def get_owner(user: CurrentUser) -> int:
    """Владелец данных берётся только из проверенного токена."""
    return user.user_id


DatabaseDep = Annotated[Database, Depends(get_database)]
DbFactory = Annotated[sessionmaker[Session], Depends(get_db_factory)]
DbSession = Annotated[Session, Depends(get_session, scope="function")]
OptionalDbFactory = Annotated[DialogFactory, Depends(get_optional_db_factory)]
OptionalDbSession = Annotated[
    Session | None, Depends(get_optional_session, scope="function")
]
Owner = Annotated[int, Depends(get_owner)]
