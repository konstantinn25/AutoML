"""Сессия на запрос, проверка JWT и маршруты личной истории."""

from collections.abc import Iterator
from typing import Annotated

import jwt
from automl_core.facts import DatasetFacts
from automl_db import datasets, history
from automl_db.errors import Conflict, NotFound
from automl_db.models import User
from automl_db.schemas import DatasetInfo, Deleted, HistoryPage, HistoryQuery
from automl_db.session import DatabaseSettings, make_engine, session_factory
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field, SecretStr
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker


class StorageSettings(DatabaseSettings):
    """Добавляет секрет подписи только на стороне HTTP-сервера."""

    jwt_secret: SecretStr | None = Field(
        default=None, description="Ключ JWT HS256 длиной от 32 байт"
    )


class Database:
    """Ресурсы одного процесса приложения."""

    def __init__(self, settings: StorageSettings, engine: Engine | None = None) -> None:
        self.secret = settings.jwt_secret
        self.engine = engine
        self.owns_engine = engine is None
        if engine is None and settings.database_url:
            self.engine = make_engine(settings)
        self.factory = session_factory(self.engine) if self.engine is not None else None

    def close(self) -> None:
        """Освобождает только созданный приложением пул."""
        if self.engine is not None and self.owns_engine:
            self.engine.dispose()


def get_factory(request: Request) -> sessionmaker[Session]:
    """Не допускает обращения к временным данным в отсутствие БД."""
    database: Database = request.app.state.database
    if database.factory is None:
        raise HTTPException(503, "Хранилище не настроено")
    return database.factory


def get_session(request: Request) -> Iterator[Session]:
    """Фиксирует запись при успехе и откатывает при исключении."""
    with get_factory(request).begin() as db:
        yield db


bearer = HTTPBearer(auto_error=False)


def _unauthorized() -> HTTPException:
    return HTTPException(
        401, "Требуется действующий JWT", headers={"WWW-Authenticate": "Bearer"}
    )


def current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> int:
    """Сервер берёт ID только из проверенного токена существующего пользователя."""
    if credentials is None:
        raise _unauthorized()
    database: Database = request.app.state.database
    if database.secret is None or len(database.secret.get_secret_value().encode()) < 32:
        raise HTTPException(503, "Проверка токена не настроена")
    try:
        values = jwt.decode(
            credentials.credentials,
            database.secret.get_secret_value(),
            algorithms=["HS256"],
            options={"require": ["exp", "sub"]},
        )
        subject = values["sub"]
        if (
            not isinstance(subject, str)
            or not subject.isascii()
            or not subject.isdecimal()
            or not 1 <= int(subject) < 2**63
        ):
            raise _unauthorized()
    except (jwt.InvalidTokenError, ValueError, TypeError, OverflowError) as exc:
        raise _unauthorized() from exc
    uid = int(subject)
    with get_factory(request)() as db:
        if db.get(User, uid) is None:
            raise _unauthorized()
    return uid


Owner = Annotated[int, Depends(current_user)]
Db = Annotated[Session, Depends(get_session, scope="function")]

router = APIRouter(
    tags=["Данные и история"],
    responses={
        401: {"description": "Нужен JWT"},
        404: {"description": "Объект не найден"},
        409: {"description": "Данные не готовы"},
        503: {"description": "Не настроено хранилище или JWT"},
    },
)


@router.get("/history")
def read_history(
    owner: Owner, db: Db, filters: Annotated[HistoryQuery, Query()]
) -> HistoryPage:
    """История текущего пользователя за полуоткрытый период."""
    return history.list_history(db, owner, filters)


@router.delete("/history")
def clear_history(request: Request, owner: Owner, db: Db) -> Deleted:
    """Очищает все прогнозы только текущего пользователя."""
    if request.query_params:
        raise HTTPException(
            422, "Очистка всей собственной истории выполняется без параметров"
        )
    return Deleted(deleted_count=history.delete_history(db, owner))


@router.get("/datasets/{dataset_id}")
def read_dataset(dataset_id: str, owner: Owner, db: Db) -> DatasetInfo:
    """Метаданные своей загрузки без серверных путей."""
    return DatasetInfo.model_validate(datasets.get_dataset(db, owner, dataset_id))


@router.get("/datasets/{dataset_id}/profile")
def read_profile(
    dataset_id: str,
    owner: Owner,
    db: Db,
    split_id: Annotated[int | None, Query(gt=0)] = None,
) -> DatasetFacts:
    """Структура или профиль явно выбранного разбиения."""
    return datasets.get_facts(db, owner, dataset_id, split_id)


def _db_error(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=404 if isinstance(exc, NotFound) else 409,
        content={"detail": str(exc)},
    )


def mount_database(
    app: FastAPI, settings: StorageSettings, engine: Engine | None = None
) -> Database:
    """Подключает хранилище к приложению и регистрирует ожидаемые ошибки."""
    database = Database(settings, engine)
    app.state.database = database
    app.include_router(router)
    app.add_exception_handler(NotFound, _db_error)
    app.add_exception_handler(Conflict, _db_error)
    return database
