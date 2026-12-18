"""Prediction history endpoints."""

import math
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_taxonomy
from app.data.taxonomy import IntentTaxonomy
from app.schemas.history import HistoryPage, PredictionOut
from app.schemas.prediction import ClassificationMethod
from app.services.history_service import delete_prediction, get_prediction, list_predictions

router = APIRouter(prefix="/history", tags=["History"])


@router.get(
    "",
    response_model=HistoryPage,
    summary="List, search and filter prediction history",
)
def read_history(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    q: str | None = Query(default=None, max_length=500, description="Substring search in the question."),
    intent: str | None = Query(default=None, max_length=64, description="Filter by predicted intent code."),
    method: ClassificationMethod | None = Query(default=None),
    min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
    date_from: datetime | None = Query(default=None, description="Inclusive lower bound (UTC)."),
    date_to: datetime | None = Query(default=None, description="Inclusive upper bound (UTC)."),
    session: Session = Depends(get_db),
    taxonomy: IntentTaxonomy = Depends(get_taxonomy),
) -> HistoryPage:
    if date_from and date_to and date_from > date_to:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="date_from must be before or equal to date_to.",
        )

    items, total = list_predictions(
        session,
        page=page,
        page_size=page_size,
        q=q,
        intent=intent,
        method=method,
        min_confidence=min_confidence,
        date_from=date_from,
        date_to=date_to,
    )
    return HistoryPage(
        items=[
            PredictionOut.from_prediction(item, taxonomy.label_ar(item.predicted_intent))
            for item in items
        ],
        total=total,
        page=page,
        page_size=page_size,
        pages=math.ceil(total / page_size) if total else 0,
    )


@router.get(
    "/{prediction_id}",
    response_model=PredictionOut,
    summary="Get a single stored prediction",
    responses={404: {"description": "Prediction not found."}},
)
def read_prediction(
    prediction_id: int,
    session: Session = Depends(get_db),
    taxonomy: IntentTaxonomy = Depends(get_taxonomy),
) -> PredictionOut:
    prediction = get_prediction(session, prediction_id)
    if prediction is None:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    return PredictionOut.from_prediction(
        prediction, taxonomy.label_ar(prediction.predicted_intent)
    )


@router.delete(
    "/{prediction_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a stored prediction",
    responses={404: {"description": "Prediction not found."}},
)
def remove_prediction(prediction_id: int, session: Session = Depends(get_db)) -> Response:
    if not delete_prediction(session, prediction_id):
        raise HTTPException(status_code=404, detail="Prediction not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
