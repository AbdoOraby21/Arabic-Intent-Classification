"""Schemas for the prediction endpoint."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.database.models import Prediction

ClassificationMethod = Literal["zero_shot", "few_shot"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={
        "example": {"question": "ما عاصمة المملكة المغربية؟", "method": "zero_shot"}
    })

    question: str = Field(min_length=1, max_length=2000, description="Arabic question to classify.")
    method: ClassificationMethod = Field(
        default="zero_shot", description="Prompting strategy: zero_shot or few_shot."
    )

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value


class PredictResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    question: str
    predicted_intent: str = Field(description="Intent code predicted by the model.")
    intent_label_ar: str = Field(description="Arabic display label for the predicted intent.")
    confidence: float | None = Field(
        default=None,
        description=(
            "Only populated when the model genuinely supports it "
            "(self-consistency agreement over multiple samples)."
        ),
    )
    confidence_method: str | None = Field(
        default=None, description="How the confidence was obtained, e.g. self_consistency."
    )
    explanation_ar: str
    processing_time_ms: float
    model_id: str
    method: ClassificationMethod
    created_at: datetime

    @classmethod
    def from_prediction(cls, prediction: Prediction, intent_label_ar: str) -> "PredictResponse":
        return cls(
            id=prediction.id,
            question=prediction.question,
            predicted_intent=prediction.predicted_intent,
            intent_label_ar=intent_label_ar,
            confidence=prediction.confidence,
            confidence_method=prediction.confidence_method,
            explanation_ar=prediction.explanation_ar,
            processing_time_ms=prediction.processing_time_ms,
            model_id=prediction.model_id,
            method=prediction.method,  # type: ignore[arg-type]
            created_at=prediction.created_at,
        )
