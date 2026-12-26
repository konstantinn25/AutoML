"""Доступ владельца к запускам обучения."""

from typing import Annotated

from automl_db import training
from automl_db.schemas import (
    ClassificationErrors,
    JobReceipt,
    JobStatus,
    Metric,
    RegressionErrors,
)
from fastapi import APIRouter, Depends, Header, HTTPException, Path, Response
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
)
from sqlalchemy.orm import Session, sessionmaker

from server.api.database import Db, Owner, get_factory
from server.celery_client import create_celery_client
from server.training_dispatch import DispatchUncertain, enqueue_training

router = APIRouter(
    tags=["Обучение"],
    responses={
        401: {"description": "Требуется действующий JWT"},
        404: {"description": "Запуск не найден"},
        503: {"description": "Не настроено хранилище или JWT"},
    },
)


JobId = Annotated[
    int, Path(alias="id", gt=0, le=2**63 - 1, description="Номер запуска")
]


@router.get("/training/{id}", summary="Получить статус обучения")
def read_training_status(
    job_id: JobId,
    owner: Owner,
    db: Db,
) -> JobStatus:
    """Возвращает состояние собственного запуска по его номеру в PostgreSQL."""
    return training.get_job(db, owner, job_id)


class TrainingStart(BaseModel):
    """Запуск по ранее подтверждённой конфигурации владельца."""

    model_config = ConfigDict(extra="forbid", strict=True)
    configuration_id: int = Field(gt=0, le=2**63 - 1, description="Номер конфигурации")


@router.post(
    "/training",
    status_code=202,
    summary="Запустить обучение",
    responses={
        200: {"model": JobReceipt, "description": "Запуск уже зарегистрирован"},
        404: {"description": "Конфигурация не найдена"},
        409: {"description": "Данные не готовы или ключ занят другой конфигурацией"},
        503: {"description": "Сервис недоступен или отправка не подтверждена"},
    },
)
def start_training(
    body: TrainingStart,
    response: Response,
    owner: Owner,
    factory: Annotated[sessionmaker[Session], Depends(get_factory)],
    key: Annotated[
        str,
        Header(
            alias="Idempotency-Key",
            min_length=1,
            max_length=128,
            pattern=r"\S",
            description="Один ключ на запуск, включая повторы запроса",
        ),
    ],
) -> JobReceipt:
    """Регистрирует запуск и передаёт новое задание исполнителю после commit."""
    try:
        client = create_celery_client()
    except ValidationError:
        raise HTTPException(503, "Очередь обучения не настроена") from None

    with client:
        try:
            receipt = enqueue_training(
                factory,
                client,
                user_id=owner,
                configuration_id=body.configuration_id,
                idempotency_key=key.strip(),
            )
        except DispatchUncertain as exc:
            raise HTTPException(
                503,
                detail={
                    "job_id": exc.job_id,
                    "message": "Отправка не подтверждена. Проверьте статус запуска.",
                },
                headers={"Location": f"/training/{exc.job_id}"},
            ) from None
    response.headers["Location"] = f"/training/{receipt.job_id}"
    if not receipt.created:
        response.status_code = 200
    return receipt


class TrainingReport(BaseModel):
    """Публичные разделы отчёта, включая результаты прежних запусков."""

    warnings: list[str] = Field(default_factory=list, description="Предупреждения")
    leaderboard: list[dict[str, JsonValue]] | None = Field(
        None, description="Сравнение моделей"
    )
    feature_importance: list[dict[str, JsonValue]] | None = Field(
        None, description="Важность признаков"
    )
    error_analysis: ClassificationErrors | RegressionErrors | None = Field(
        None, discriminator="kind", description="Анализ ошибок на test"
    )


class TrainingResults(BaseModel):
    """Опубликованный результат без внутренних путей и служебных идентификаторов."""

    job_id: int = Field(description="Номер запуска")
    configuration_id: int = Field(description="Номер подтверждённой конфигурации")
    model_id: int = Field(description="Номер модели для предсказаний")
    model_name: str = Field(description="Название выбранной модели")
    metrics: list[Metric] = Field(description="Оценки модели в исходных единицах")
    report: TrainingReport = Field(description="Отчёт об обучении")


@router.get(
    "/training/{id}/results",
    summary="Получить результаты обучения",
    responses={409: {"description": "Результат не опубликован"}},
)
def read_training_results(job_id: JobId, owner: Owner, db: Db) -> TrainingResults:
    """Возвращает только завершённый запуск текущего пользователя."""
    model, metrics, job = training.get_results(db, owner, job_id)
    return TrainingResults(
        job_id=job_id,
        configuration_id=job.configuration_id,
        model_id=model.id,
        model_name=model.name,
        metrics=metrics,
        report=TrainingReport.model_validate(job.report or {}),
    )


class ModelFeature(BaseModel):
    """Публичное описание входного столбца без значений из датасета."""

    name: str = Field(description="Имя признака")
    dtype: str = Field(description="Тип столбца в pandas")


class PublishedModel(BaseModel):
    """Данные для выбора модели и перехода к отчёту."""

    model_id: int = Field(description="Номер модели для предсказаний")
    job_id: int = Field(description="Номер завершённого запуска")
    model_name: str = Field(description="Название выбранной модели")
    created_at: AwareDatetime = Field(description="Время публикации")
    feature_schema: list[ModelFeature] = Field(
        description="Входные признаки в порядке обучения"
    )


@router.get("/models", summary="Получить список опубликованных моделей")
def read_models(owner: Owner, db: Db) -> list[PublishedModel]:
    """Возвращает модели текущего пользователя, начиная с последней публикации."""
    return [
        PublishedModel(
            model_id=model.id,
            job_id=model.training_job_id,
            model_name=model.name,
            created_at=model.created_at,
            feature_schema=[
                ModelFeature.model_validate(column) for column in model.feature_schema
            ],
        )
        for model in training.list_models(db, owner)
    ]
