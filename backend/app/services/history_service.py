"""Prediction history queries with search, filtering and pagination."""

from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.models import Prediction
from app.utils.time import to_naive_utc


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def list_predictions(
    session: Session,
    *,
    page: int = 1,
    page_size: int = 20,
    q: str | None = None,
    intent: str | None = None,
    method: str | None = None,
    min_confidence: float | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
) -> tuple[list[Prediction], int]:
    statements = [select(Prediction)]
    filters = []

    if q:
        filters.append(Prediction.question.ilike(f"%{_escape_like(q)}%", escape="\\"))
    if intent:
        filters.append(Prediction.predicted_intent == intent)
    if method:
        filters.append(Prediction.method == method)
    if min_confidence is not None:
        filters.append(Prediction.confidence >= min_confidence)
    if date_from is not None:
        filters.append(Prediction.created_at >= to_naive_utc(date_from))
    if date_to is not None:
        filters.append(Prediction.created_at <= to_naive_utc(date_to))

    if filters:
        statements[0] = statements[0].where(*filters)

    total = session.scalar(
        select(func.count(Prediction.id)).where(*filters)
    ) or 0

    items = (
        session.scalars(
            statements[0]
            .order_by(Prediction.created_at.desc(), Prediction.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        .all()
    )
    return list(items), int(total)


def get_prediction(session: Session, prediction_id: int) -> Prediction | None:
    return session.get(Prediction, prediction_id)


def delete_prediction(session: Session, prediction_id: int) -> bool:
    prediction = session.get(Prediction, prediction_id)
    if prediction is None:
        return False
    session.delete(prediction)
    session.commit()
    return True
