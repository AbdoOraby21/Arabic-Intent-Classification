"""Prediction endpoint."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_llm_service, get_settings, get_taxonomy
from app.core.config import Settings
from app.data.taxonomy import IntentTaxonomy
from app.schemas.prediction import PredictRequest, PredictResponse
from app.services.llm_service import LLMService
from app.services.prediction_service import PredictionService

router = APIRouter(prefix="/predict", tags=["Prediction"])

_ERROR_RESPONSES = {
    502: {"description": "The LLM provider failed or returned an unparsable answer."},
    503: {"description": "No LLM provider is configured on this server."},
}


@router.post(
    "",
    response_model=PredictResponse,
    summary="Classify an Arabic question",
    description=(
        "Classifies a Modern Standard Arabic question into an intent using "
        "zero-shot or few-shot prompting. The prediction is stored in history. "
        "`confidence` is null unless the server is configured with multiple "
        "LLM samples (self-consistency)."
    ),
    responses=_ERROR_RESPONSES,
)
async def predict(
    payload: PredictRequest,
    session: Session = Depends(get_db),
    llm: LLMService = Depends(get_llm_service),
    taxonomy: IntentTaxonomy = Depends(get_taxonomy),
    settings: Settings = Depends(get_settings),
) -> PredictResponse:
    service = PredictionService(session, llm, taxonomy, few_shot_k=settings.few_shot_k)
    prediction = await service.predict(question=payload.question, method=payload.method)
    return PredictResponse.from_prediction(
        prediction, taxonomy.label_ar(prediction.predicted_intent)
    )
