"""Предсказание для одной строки и сохранение личной истории."""

from automl_db.history import record_prediction
from automl_db.schemas import ForwardRequest, ForwardResponse
from automl_db.training import get_model
from fastapi import APIRouter, HTTPException
from pydantic import ValidationError

from server.api.dependencies import DbFactory, Owner
from server.celery_client import create_celery_client
from server.prediction_dispatch import (
    InvalidFeatures,
    PredictionTimeout,
    PredictionUnavailable,
    dispatch_prediction,
)

router = APIRouter(tags=["Предсказания"])


@router.post(
    "/forward",
    summary="Получить предсказание и сохранить его в истории",
    response_model_exclude_none=True,
    responses={
        401: {"description": "Требуется действующий JWT"},
        404: {"description": "Модель не найдена"},
        503: {"description": "Сервис предсказаний недоступен"},
        504: {"description": "Истекло время ожидания прогноза"},
    },
)
def forward(
    body: ForwardRequest,
    owner: Owner,
    factory: DbFactory,
) -> ForwardResponse:
    """Для прогноза нужны model_id из GET /models и значения всех входных признаков."""
    try:
        client = create_celery_client()
    except ValidationError:
        raise HTTPException(503, "Очередь предсказаний не настроена") from None

    with factory.begin() as db:
        _ = get_model(db, owner, body.model_id)

    with client:
        try:
            result = dispatch_prediction(client, user_id=owner, request=body)
        except InvalidFeatures as exc:
            raise HTTPException(422, str(exc)) from None
        except PredictionTimeout:
            raise HTTPException(504, "Истекло время ожидания прогноза") from None
        except PredictionUnavailable:
            raise HTTPException(503, "Сервис предсказаний недоступен") from None

    response = ForwardResponse(model_id=body.model_id, **result.model_dump())

    with factory.begin() as db:
        _ = record_prediction(db, owner, body.model_id, result)

    return response
