"""Schemas for the prediction history endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.database.models import Prediction


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    question: str
    predicted_intent: str
    intent_label_ar: str
    confidence: float | None
    confidence_method: str | None
    explanation_ar: str
    method: Literal["zero_shot", "few_shot"]
    model_id: str
    processing_time_ms: float
    experiment_id: int | None
    created_at: datetime

    @classmethod
    def from_prediction(cls, prediction: Prediction, intent_label_ar: str) -> "PredictionOut":
        return cls(
            id=prediction.id,
            question=prediction.question,
            predicted_intent=prediction.predicted_intent,
            intent_label_ar=intent_label_ar,
            confidence=prediction.confidence,
            confidence_method=prediction.confidence_method,
            explanation_ar=prediction.explanation_ar,
            method=prediction.method,  # type: ignore[arg-type]
            model_id=prediction.model_id,
            processing_time_ms=prediction.processing_time_ms,
            experiment_id=prediction.experiment_id,
            created_at=prediction.created_at,
        )


class HistoryPage(BaseModel):
    items: list[PredictionOut]
    total: int = Field(description="Total matching predictions before pagination.")
    page: int
    page_size: int
    pages: int
