"""Analytics endpoints backed by real stored data."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_taxonomy
from app.data.taxonomy import IntentTaxonomy
from app.database.models import Experiment, Prediction
from app.schemas.analytics import (
    AnalyticsOverview,
    DailyActivity,
    ExperimentComparison,
    IntentCount,
    MethodStats,
)
from app.services import analytics_service

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get(
    "/overview",
    response_model=AnalyticsOverview,
    summary="Aggregated statistics over stored predictions and experiments",
)
def overview(
    activity_days: int = Query(default=7, ge=1, le=90),
    session: Session = Depends(get_db),
    taxonomy: IntentTaxonomy = Depends(get_taxonomy),
) -> AnalyticsOverview:
    total_predictions = int(
        session.scalar(select(func.count(Prediction.id))) or 0
    )
    activity = analytics_service.daily_activity(session, days=max(activity_days, 7))
    total_experiments = int(
        session.scalar(select(func.count(Experiment.id))) or 0
    )
    completed_experiments = int(
        session.scalar(
            select(func.count(Experiment.id)).where(Experiment.status == "completed")
        )
        or 0
    )
    avg_time = session.scalar(select(func.avg(Prediction.processing_time_ms)))
    avg_confidence = session.scalar(
        select(func.avg(Prediction.confidence)).where(Prediction.confidence.is_not(None))
    )

    intent_rows = analytics_service.intent_distribution(session)
    return AnalyticsOverview(
        total_predictions=total_predictions,
        predictions_last_7_days=sum(count for _, count in activity[-7:]),
        total_experiments=total_experiments,
        completed_experiments=completed_experiments,
        avg_processing_time_ms=round(float(avg_time), 2) if avg_time is not None else None,
        avg_confidence=round(float(avg_confidence), 4) if avg_confidence is not None else None,
        intent_distribution=[
            IntentCount(
                intent=row.intent,
                label_ar=taxonomy.label_ar(row.intent),
                count=row.count,
            )
            for row in intent_rows
        ],
        method_distribution=analytics_service.method_distribution(session),
        activity=[
            DailyActivity(date=day, count=count)
            for day, count in activity[-activity_days:]
        ],
    )


@router.get(
    "/intents",
    response_model=list[IntentCount],
    summary="Intent distribution across stored predictions",
)
def intents(
    session: Session = Depends(get_db), taxonomy: IntentTaxonomy = Depends(get_taxonomy)
) -> list[IntentCount]:
    return [
        IntentCount(
            intent=row.intent, label_ar=taxonomy.label_ar(row.intent), count=row.count
        )
        for row in analytics_service.intent_distribution(session)
    ]


@router.get(
    "/methods",
    response_model=list[MethodStats],
    summary="Prediction volume and averages per classification method",
)
def methods(session: Session = Depends(get_db)) -> list[MethodStats]:
    return analytics_service.method_distribution(session)


@router.get(
    "/activity",
    response_model=list[DailyActivity],
    summary="Recent prediction activity per day (UTC)",
)
def activity(
    days: int = Query(default=7, ge=1, le=90), session: Session = Depends(get_db)
) -> list[DailyActivity]:
    return [
        DailyActivity(date=day, count=count)
        for day, count in analytics_service.daily_activity(session, days=days)
    ]


@router.get(
    "/experiments",
    response_model=list[ExperimentComparison],
    summary="Comparison of the latest completed experiments",
)
def experiments(
    limit: int = Query(default=10, ge=1, le=100), session: Session = Depends(get_db)
) -> list[ExperimentComparison]:
    return analytics_service.experiment_comparison(session, limit=limit)
