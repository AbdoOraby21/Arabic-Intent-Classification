"""Experiment (zero-shot / few-shot evaluation) endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_llm_service, get_settings, get_taxonomy
from app.core.config import Settings
from app.data.taxonomy import IntentTaxonomy
from app.schemas.experiment import (
    ClassificationMethod,
    ExperimentOut,
    ExperimentRunRequest,
)
from app.services.experiment_service import DatasetError, ExperimentService
from app.services.llm_service import LLMService

router = APIRouter(prefix="/experiments", tags=["Experiments"])


def _query_service(
    session: Session, taxonomy: IntentTaxonomy, settings: Settings
) -> ExperimentService:
    return ExperimentService(
        session, None, taxonomy, few_shot_k=settings.few_shot_k, dataset_dir=settings.dataset_dir
    )


@router.post(
    "/run",
    response_model=ExperimentOut,
    summary="Run a zero-shot or few-shot evaluation",
    description=(
        "Runs the configured LLM over a labelled dataset and stores the "
        "experiment together with its computed metrics. Provide either inline "
        "`samples` or a `dataset_path` resolved inside DATASET_DIR."
    ),
    responses={
        400: {"description": "Invalid or unreadable dataset."},
        502: {"description": "The LLM provider failed or returned an unparsable answer."},
        503: {"description": "No LLM provider is configured on this server."},
    },
)
async def run_experiment(
    payload: ExperimentRunRequest,
    session: Session = Depends(get_db),
    llm: LLMService = Depends(get_llm_service),
    taxonomy: IntentTaxonomy = Depends(get_taxonomy),
    settings: Settings = Depends(get_settings),
) -> ExperimentOut:
    service = ExperimentService(
        session, llm, taxonomy, few_shot_k=settings.few_shot_k, dataset_dir=settings.dataset_dir
    )
    try:
        experiment = await service.run(payload)
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ExperimentOut.from_model(experiment)


@router.get(
    "",
    response_model=list[ExperimentOut],
    summary="List experiments (newest first)",
)
def list_experiments(
    limit: int = Query(default=20, ge=1, le=100),
    method: ClassificationMethod | None = Query(default=None),
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    taxonomy: IntentTaxonomy = Depends(get_taxonomy),
) -> list[ExperimentOut]:
    service = _query_service(session, taxonomy, settings)
    return [
        ExperimentOut.from_model(experiment)
        for experiment in service.list_experiments(limit=limit, method=method)
    ]


@router.get(
    "/{experiment_id}",
    response_model=ExperimentOut,
    summary="Get an experiment with its metrics",
    responses={404: {"description": "Experiment not found."}},
)
def get_experiment(
    experiment_id: int,
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    taxonomy: IntentTaxonomy = Depends(get_taxonomy),
) -> ExperimentOut:
    service = _query_service(session, taxonomy, settings)
    experiment = service.get_experiment(experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return ExperimentOut.from_model(experiment)


@router.delete(
    "/{experiment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an experiment and its metrics",
    responses={404: {"description": "Experiment not found."}},
)
def delete_experiment(
    experiment_id: int,
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    taxonomy: IntentTaxonomy = Depends(get_taxonomy),
) -> Response:
    service = _query_service(session, taxonomy, settings)
    if not service.delete_experiment(experiment_id):
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
