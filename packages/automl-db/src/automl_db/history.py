"""История прогнозов. Все операции требуют проверенный ID владельца."""

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from .models import Prediction
from .schemas import HistoryEntry, HistoryPage, HistoryQuery, PredictionResult
from .training import get_model


def record_prediction(
    db: Session, user_id: int, model_id: int, result: PredictionResult
) -> HistoryEntry:
    """Сохраняет ответ модели без входных данных пользователя."""
    get_model(db, user_id, model_id)
    row = Prediction(
        user_id=user_id, model_id=model_id, **result.model_dump(mode="json")
    )
    db.add(row)
    db.flush()
    return HistoryEntry.model_validate(row)


def list_history(db: Session, user_id: int, query: HistoryQuery) -> HistoryPage:
    """Фильтрует личную историю и возвращает число записей до пагинации."""
    filters = [Prediction.user_id == user_id]
    if query.model_id is not None:
        filters.append(Prediction.model_id == query.model_id)
    if query.date_from:
        filters.append(Prediction.created_at >= query.date_from)
    if query.date_to:
        filters.append(Prediction.created_at < query.date_to)
    total = db.scalar(select(func.count()).select_from(Prediction).where(*filters)) or 0
    rows = db.scalars(
        select(Prediction)
        .where(*filters)
        .order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .offset(query.offset)
        .limit(query.limit)
    )
    return HistoryPage(
        items=[HistoryEntry.model_validate(p) for p in rows],
        total=total,
        limit=query.limit,
        offset=query.offset,
    )


def delete_history(db: Session, user_id: int) -> int:
    """Возвращает число удалённых прогнозов в рамках одного SQL-запроса."""
    removed = (
        delete(Prediction)
        .where(Prediction.user_id == user_id)
        .returning(Prediction.id)
        .cte("removed")
    )
    return db.scalar(select(func.count()).select_from(removed)) or 0
