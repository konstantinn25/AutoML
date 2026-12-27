"""Сессия на запрос и маршруты загрузки датасетов и личной истории."""

from typing import Annotated, Literal

from automl_core.facts import DatasetFacts
from automl_db import datasets, history
from automl_db.errors import Conflict, NotFound
from automl_db.schemas import DatasetInfo, Deleted, HistoryPage, HistoryQuery
from fastapi import (
    APIRouter,
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from server.api.dependencies import DatabaseDep, DbSession, Owner
from server.storage.uploads import InvalidUpload, save_upload, submit_profile


class DatasetCreated(BaseModel):
    """Квитанция загрузки без серверных путей."""

    dataset_id: str = Field(description="Идентификатор для чтения метаданных и профиля")
    profile_status: Literal["pending"] = Field(
        default="pending", description="Профиль ожидает обработки"
    )


router = APIRouter(
    tags=["Данные и история"],
    responses={
        401: {"description": "Нужен JWT"},
        404: {"description": "Объект не найден"},
        409: {"description": "Данные не готовы"},
        503: {"description": "Не настроено хранилище"},
    },
)


history_router = APIRouter(tags=["История"], responses=router.responses)


@history_router.get("/history")
def read_history(
    owner: Owner, db: DbSession, filters: Annotated[HistoryQuery, Query()]
) -> HistoryPage:
    """История текущего пользователя за полуоткрытый период."""
    return history.list_history(db, owner, filters)


@history_router.delete(
    "/history",
    responses={422: {"description": "Очистка истории не принимает параметры запроса"}},
)
def clear_history(request: Request, owner: Owner, db: DbSession) -> Deleted:
    """Очищает все прогнозы только текущего пользователя."""
    if request.query_params:
        raise HTTPException(
            422, "Очистка всей собственной истории выполняется без параметров"
        )
    return Deleted(deleted_count=history.delete_history(db, owner))


@router.post(
    "/datasets",
    status_code=201,
    responses={400: {"description": "Неверный CSV или ZIP"}},
)
def upload_dataset(
    request: Request,
    owner: Owner,
    background: BackgroundTasks,
    database: DatabaseDep,
    file: Annotated[UploadFile, File(description="CSV или ZIP с таблицами CSV")],
    member: Annotated[str | None, Form(description="Имя таблицы внутри ZIP")] = None,
) -> DatasetCreated:
    """Сохраняет исходник текущего пользователя для последующего анализа."""
    send = database.enqueue_profile

    _ = request

    try:
        dataset_id, job = save_upload(
            database.factory,
            database.storage_root,
            owner,
            file.filename,
            file.file,
            member=member,
            require_selection=send is not None,
        )
    except InvalidUpload as exc:
        raise HTTPException(400, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(503, "Не удалось сохранить исходный файл") from exc

    if send is not None and job is not None:
        background.add_task(submit_profile, database.factory, send, job)

    return DatasetCreated(dataset_id=dataset_id)


@router.get("/datasets/{dataset_id}")
def read_dataset(dataset_id: str, owner: Owner, db: DbSession) -> DatasetInfo:
    """Метаданные своей загрузки без серверных путей."""
    return DatasetInfo.model_validate(datasets.get_dataset(db, owner, dataset_id))


@router.get("/datasets/{dataset_id}/profile")
def read_profile(
    dataset_id: str,
    owner: Owner,
    db: DbSession,
    split_id: Annotated[int | None, Query(gt=0)] = None,
) -> DatasetFacts:
    """Структура или профиль явно выбранного разбиения."""
    return datasets.get_facts(db, owner, dataset_id, split_id)


def install_database_error_handlers(app: FastAPI) -> None:
    """Регистрирует ожидаемые ошибки метаданных на ответы API."""
    app.add_exception_handler(NotFound, _db_error)
    app.add_exception_handler(Conflict, _db_error)


def _db_error(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=404 if isinstance(exc, NotFound) else 409,
        content={"detail": str(exc)},
    )
