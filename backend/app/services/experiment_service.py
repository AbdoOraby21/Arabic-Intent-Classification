"""Experiment runs: dataset loading, LLM evaluation and metric persistence."""

import csv
import json
import logging
import time
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.data.taxonomy import IntentTaxonomy
from app.database.models import Experiment, ExperimentMetric, Prediction
from app.schemas.experiment import EvalSample, ExperimentRunRequest
from app.services.evaluation import compute_metrics
from app.services.few_shot import FewShotClassifier
from app.services.llm_service import LLMError, LLMService
from app.services.zero_shot import ZeroShotClassifier
from app.utils.time import utcnow

logger = logging.getLogger(__name__)

SUPPORTED_DATASET_SUFFIXES = {".jsonl", ".json", ".csv"}


class DatasetError(ValueError):
    """Raised when a dataset cannot be resolved or parsed."""


def _sample_from_mapping(raw: object, location: str) -> EvalSample:
    if not isinstance(raw, dict):
        raise DatasetError(f"{location}: expected a JSON object.")
    question = raw.get("question")
    intent = raw.get("intent")
    if not isinstance(question, str) or not isinstance(intent, str):
        raise DatasetError(
            f"{location}: expected string fields 'question' and 'intent'."
        )
    try:
        return EvalSample(question=question, intent=intent)
    except ValueError as exc:
        raise DatasetError(f"{location}: invalid sample ({exc}).") from exc


def parse_dataset(path: Path) -> list[EvalSample]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".jsonl":
            samples = []
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        raw = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise DatasetError(
                            f"{path.name}:{line_number}: invalid JSON ({exc.msg})."
                        ) from exc
                    samples.append(_sample_from_mapping(raw, f"{path.name}:{line_number}"))
            return samples

        if suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("samples")
            if not isinstance(data, list):
                raise DatasetError(
                    f"{path.name}: expected a JSON list or an object with a 'samples' list."
                )
            return [
                _sample_from_mapping(raw, f"{path.name}[{index}]")
                for index, raw in enumerate(data)
            ]

        if suffix == ".csv":
            samples = []
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None or not {
                    "question",
                    "intent",
                }.issubset(reader.fieldnames):
                    raise DatasetError(
                        f"{path.name}: CSV must contain 'question' and 'intent' columns."
                    )
                for row_number, row in enumerate(reader, start=2):
                    samples.append(
                        _sample_from_mapping(
                            {"question": row.get("question"), "intent": row.get("intent")},
                            f"{path.name}:{row_number}",
                        )
                    )
            return samples
    except OSError as exc:
        raise DatasetError(f"Could not read dataset file: {exc}") from exc

    raise DatasetError(
        f"Unsupported dataset format '{suffix}'. Use one of: "
        f"{', '.join(sorted(SUPPORTED_DATASET_SUFFIXES))}."
    )


class ExperimentService:
    def __init__(
        self,
        session: Session,
        llm: LLMService | None,
        taxonomy: IntentTaxonomy,
        *,
        few_shot_k: int = 4,
        dataset_dir: str = "data",
    ) -> None:
        self.session = session
        self.llm = llm
        self.taxonomy = taxonomy
        self.few_shot_k = few_shot_k
        self.dataset_dir = Path(dataset_dir)

    def resolve_dataset(self, dataset_path: str) -> tuple[str, list[EvalSample]]:
        base = self.dataset_dir.resolve()
        candidate = (base / dataset_path).resolve()
        if not candidate.is_relative_to(base):
            raise DatasetError("dataset_path must stay inside the configured dataset directory.")
        if not candidate.is_file():
            raise DatasetError(f"Dataset file not found: {dataset_path}")
        return candidate.name, parse_dataset(candidate)

    def _classifier(self, method: str):
        if self.llm is None:
            raise RuntimeError("An LLM service is required to run an experiment.")
        if method == "zero_shot":
            return ZeroShotClassifier(self.llm, self.taxonomy)
        if method == "few_shot":
            return FewShotClassifier(self.llm, self.taxonomy, k=self.few_shot_k)
        raise DatasetError(f"Unsupported classification method: {method}")

    async def run(self, request: ExperimentRunRequest) -> Experiment:
        if self.llm is None:
            raise RuntimeError("An LLM service is required to run an experiment.")
        if request.samples is not None:
            dataset_name = "inline"
            samples = list(request.samples)
        else:
            assert request.dataset_path is not None
            dataset_name, samples = self.resolve_dataset(request.dataset_path)

        if request.limit is not None:
            samples = samples[: request.limit]
        if not samples:
            raise DatasetError("The dataset is empty.")

        classifier = self._classifier(request.method)
        experiment = Experiment(
            name=request.name or f"{request.method} evaluation",
            method=request.method,
            dataset_name=dataset_name,
            dataset_size=len(samples),
            model_id=self.llm.model_id,
            status="running",
        )
        self.session.add(experiment)
        self.session.commit()
        self.session.refresh(experiment)
        experiment_id = experiment.id

        started = time.perf_counter()
        y_true: list[str] = []
        y_pred: list[str] = []
        pending_predictions: list[Prediction] = []
        model_id = self.llm.model_id

        try:
            for sample in samples:
                sample_started = time.perf_counter()
                result = await classifier.classify(sample.question)
                elapsed_ms = round((time.perf_counter() - sample_started) * 1000, 2)
                model_id = result.model_id or model_id
                y_true.append(sample.intent)
                y_pred.append(result.intent)

                if request.save_predictions:
                    pending_predictions.append(
                        Prediction(
                            question=sample.question,
                            predicted_intent=result.intent,
                            confidence=result.confidence,
                            confidence_method=result.confidence_method,
                            explanation_ar=result.explanation_ar,
                            method=request.method,
                            model_id=result.model_id,
                            processing_time_ms=elapsed_ms,
                            experiment_id=experiment_id,
                        )
                    )

            evaluation = compute_metrics(y_true, y_pred)

            experiment.model_id = model_id
            experiment.status = "completed"
            experiment.duration_ms = round((time.perf_counter() - started) * 1000, 2)
            experiment.completed_at = utcnow()
            experiment.metrics = ExperimentMetric(
                accuracy=evaluation.accuracy,
                macro_precision=evaluation.macro_precision,
                macro_recall=evaluation.macro_recall,
                macro_f1=evaluation.macro_f1,
                weighted_f1=evaluation.weighted_f1,
                n_samples=evaluation.n_samples,
                labels=list(evaluation.labels),
                confusion_matrix=evaluation.confusion_matrix,
                per_class={
                    label: {
                        "precision": metrics.precision,
                        "recall": metrics.recall,
                        "f1": metrics.f1,
                        "support": metrics.support,
                    }
                    for label, metrics in evaluation.per_class.items()
                },
            )
            if pending_predictions:
                self.session.add_all(pending_predictions)
            self.session.commit()
            self.session.refresh(experiment)

            logger.info(
                "Experiment %s completed method=%s samples=%s accuracy=%s",
                experiment_id,
                request.method,
                evaluation.n_samples,
                evaluation.accuracy,
            )
            return experiment
        except LLMError as exc:
            self.session.rollback()
            failed = self.session.get(Experiment, experiment_id)
            if failed is not None:
                failed.status = "failed"
                failed.error_message = str(exc)[:500]
                failed.completed_at = utcnow()
                self.session.commit()
            logger.warning("Experiment %s failed: %s", experiment_id, exc)
            raise

    def list_experiments(
        self, *, limit: int = 20, method: str | None = None
    ) -> list[Experiment]:
        statement = (
            select(Experiment)
            .options(joinedload(Experiment.metrics))
            .order_by(Experiment.created_at.desc(), Experiment.id.desc())
            .limit(limit)
        )
        if method:
            statement = statement.where(Experiment.method == method)
        return list(self.session.scalars(statement).unique().all())

    def get_experiment(self, experiment_id: int) -> Experiment | None:
        return self.session.scalar(
            select(Experiment)
            .options(joinedload(Experiment.metrics))
            .where(Experiment.id == experiment_id)
        )

    def delete_experiment(self, experiment_id: int) -> bool:
        experiment = self.session.get(Experiment, experiment_id)
        if experiment is None:
            return False
        self.session.delete(experiment)
        self.session.commit()
        return True
