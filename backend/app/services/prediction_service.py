"""Orchestrates a single prediction request: classify, time and persist."""

import logging
import time

from sqlalchemy.orm import Session

from app.data.taxonomy import IntentTaxonomy
from app.database.models import Prediction
from app.services.few_shot import FewShotClassifier
from app.services.llm_service import LLMService
from app.services.zero_shot import ZeroShotClassifier

logger = logging.getLogger(__name__)

Classifier = ZeroShotClassifier | FewShotClassifier


class PredictionService:
    def __init__(
        self,
        session: Session,
        llm: LLMService,
        taxonomy: IntentTaxonomy,
        *,
        few_shot_k: int = 4,
    ) -> None:
        self.session = session
        self.llm = llm
        self.taxonomy = taxonomy
        self.few_shot_k = few_shot_k

    def build_classifier(self, method: str) -> Classifier:
        if method == "zero_shot":
            return ZeroShotClassifier(self.llm, self.taxonomy)
        if method == "few_shot":
            return FewShotClassifier(self.llm, self.taxonomy, k=self.few_shot_k)
        raise ValueError(f"Unsupported classification method: {method}")

    async def predict(self, *, question: str, method: str) -> Prediction:
        classifier = self.build_classifier(method)

        started = time.perf_counter()
        result = await classifier.classify(question)
        processing_time_ms = round((time.perf_counter() - started) * 1000, 2)

        prediction = Prediction(
            question=question,
            predicted_intent=result.intent,
            confidence=result.confidence,
            confidence_method=result.confidence_method,
            explanation_ar=result.explanation_ar,
            method=method,
            model_id=result.model_id,
            processing_time_ms=processing_time_ms,
        )
        self.session.add(prediction)
        self.session.commit()
        self.session.refresh(prediction)

        logger.info(
            "Prediction stored id=%s intent=%s method=%s", prediction.id, result.intent, method
        )
        return prediction
