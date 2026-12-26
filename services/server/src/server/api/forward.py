"""Предсказание для одной строки и сохранение личной истории."""

from typing import Annotated

from automl_db import history, training
from automl_db.schemas import ForwardRequest, ForwardResponse
from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from server.api.database import Owner, get_factory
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
    factory: Annotated[sessionmaker[Session], Depends(get_factory)],
) -> ForwardResponse:
    """Для прогноза нужны model_id из GET /models и значения всех входных признаков."""
    with factory() as db:
        training.get_model(db, owner, body.model_id)

    try:
        client = create_celery_client()
    except ValidationError:
        raise HTTPException(503, "Очередь предсказаний не настроена") from None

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
        history.record_prediction(db, owner, body.model_id, result)
    return response
