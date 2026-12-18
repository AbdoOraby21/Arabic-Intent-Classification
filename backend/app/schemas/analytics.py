"""Schemas for database-backed analytics."""

from datetime import date, datetime

from pydantic import BaseModel, Field


class IntentCount(BaseModel):
    intent: str
    label_ar: str
    count: int


class MethodStats(BaseModel):
    method: str
    count: int
    avg_processing_time_ms: float | None
    avg_confidence: float | None


class DailyActivity(BaseModel):
    date: date
    count: int


class AnalyticsOverview(BaseModel):
    total_predictions: int
    predictions_last_7_days: int
    total_experiments: int
    completed_experiments: int
    avg_processing_time_ms: float | None
    avg_confidence: float | None
    intent_distribution: list[IntentCount]
    method_distribution: list[MethodStats]
    activity: list[DailyActivity]


class ExperimentComparison(BaseModel):
    experiment_id: int
    name: str
    method: str
    model_id: str | None
    dataset_name: str
    dataset_size: int
    created_at: datetime
    accuracy: float | None
    macro_f1: float | None
    weighted_f1: float | None
