"""Schemas for experiment runs and evaluation metrics."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.database.models import Experiment

ClassificationMethod = Literal["zero_shot", "few_shot"]


class EvalSample(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    intent: str = Field(min_length=1, max_length=64, description="Gold intent label.")

    @field_validator("question", "intent")
    @classmethod
    def strip_values(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value must not be empty")
        return value


class ExperimentRunRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "name": "zero-shot baseline",
            "method": "zero_shot",
            "dataset_path": "sample_eval.jsonl",
            "limit": 20,
        }
    })

    name: str | None = Field(default=None, max_length=200)
    method: ClassificationMethod = "zero_shot"
    samples: list[EvalSample] | None = Field(
        default=None, max_length=500, description="Inline labelled samples."
    )
    dataset_path: str | None = Field(
        default=None,
        max_length=500,
        description="Dataset file resolved inside DATASET_DIR (.jsonl, .json or .csv).",
    )
    limit: int | None = Field(default=None, ge=1, le=500)
    save_predictions: bool = Field(
        default=False, description="Also store each evaluated question in the prediction history."
    )

    @model_validator(mode="after")
    def exactly_one_source(self) -> "ExperimentRunRequest":
        if (self.samples is None) == (self.dataset_path is None):
            raise ValueError("Provide exactly one of 'samples' or 'dataset_path'.")
        return self


class PerClassMetric(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


class ExperimentMetricsOut(BaseModel):
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    n_samples: int
    labels: list[str]
    confusion_matrix: dict[str, dict[str, int]] = Field(
        description="Rows are gold labels, columns are predicted labels."
    )
    per_class: dict[str, PerClassMetric]


class ExperimentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    method: ClassificationMethod
    dataset_name: str
    dataset_size: int
    model_id: str | None
    status: str
    error_message: str | None
    duration_ms: float | None
    created_at: datetime
    completed_at: datetime | None
    metrics: ExperimentMetricsOut | None

    @classmethod
    def from_model(cls, experiment: Experiment) -> "ExperimentOut":
        metrics = None
        if experiment.metrics is not None:
            stored: Any = experiment.metrics
            metrics = ExperimentMetricsOut(
                accuracy=stored.accuracy,
                macro_precision=stored.macro_precision,
                macro_recall=stored.macro_recall,
                macro_f1=stored.macro_f1,
                weighted_f1=stored.weighted_f1,
                n_samples=stored.n_samples,
                labels=list(stored.labels),
                confusion_matrix=stored.confusion_matrix,
                per_class=stored.per_class,
            )
        return cls(
            id=experiment.id,
            name=experiment.name,
            method=experiment.method,  # type: ignore[arg-type]
            dataset_name=experiment.dataset_name,
            dataset_size=experiment.dataset_size,
            model_id=experiment.model_id,
            status=experiment.status,
            error_message=experiment.error_message,
            duration_ms=experiment.duration_ms,
            created_at=experiment.created_at,
            completed_at=experiment.completed_at,
            metrics=metrics,
        )
