"""Database-backed analytics computed from stored predictions and experiments."""

from collections import Counter
from datetime import date, datetime, time, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.database.models import Experiment, Prediction
from app.schemas.analytics import (
    ExperimentComparison,
    IntentCount,
    MethodStats,
)
from app.utils.time import utcnow


def intent_distribution(session: Session) -> list[IntentCount]:
    rows = session.execute(
        select(Prediction.predicted_intent, func.count(Prediction.id))
        .group_by(Prediction.predicted_intent)
        .order_by(func.count(Prediction.id).desc(), Prediction.predicted_intent)
    ).all()
    return [
        IntentCount(intent=intent, label_ar=intent, count=int(count))
        for intent, count in rows
    ]


def method_distribution(session: Session) -> list[MethodStats]:
    rows = session.execute(
        select(
            Prediction.method,
            func.count(Prediction.id),
            func.avg(Prediction.processing_time_ms),
            func.avg(Prediction.confidence),
        )
        .group_by(Prediction.method)
        .order_by(Prediction.method)
    ).all()
    return [
        MethodStats(
            method=method,
            count=int(count),
            avg_processing_time_ms=round(float(avg_time), 2) if avg_time is not None else None,
            avg_confidence=round(float(avg_conf), 4) if avg_conf is not None else None,
        )
        for method, count, avg_time, avg_conf in rows
    ]


def daily_activity(session: Session, *, days: int = 7) -> list[tuple[date, int]]:
    """Predictions per day for the last ``days`` days (UTC), including empty days.

    Bucketing is done in Python so the query behaves identically on SQLite and
    PostgreSQL.
    """
    today = utcnow().date()
    start = today - timedelta(days=days - 1)
    since = datetime.combine(start, time.min)

    timestamps = session.scalars(
        select(Prediction.created_at).where(Prediction.created_at >= since)
    ).all()
    counts = Counter(ts.date() for ts in timestamps)
    return [
        (start + timedelta(days=offset), counts.get(start + timedelta(days=offset), 0))
        for offset in range(days)
    ]


def experiment_comparison(
    session: Session, *, limit: int = 10
) -> list[ExperimentComparison]:
    experiments = (
        session.scalars(
            select(Experiment)
            .options(joinedload(Experiment.metrics))
            .where(Experiment.status == "completed")
            .order_by(Experiment.created_at.desc(), Experiment.id.desc())
            .limit(limit)
        )
        .unique()
        .all()
    )
    comparisons = []
    for experiment in experiments:
        metrics = experiment.metrics
        comparisons.append(
            ExperimentComparison(
                experiment_id=experiment.id,
                name=experiment.name,
                method=experiment.method,
                model_id=experiment.model_id,
                dataset_name=experiment.dataset_name,
                dataset_size=experiment.dataset_size,
                created_at=experiment.created_at,
                accuracy=metrics.accuracy if metrics else None,
                macro_f1=metrics.macro_f1 if metrics else None,
                weighted_f1=metrics.weighted_f1 if metrics else None,
            )
        )
    return comparisons
