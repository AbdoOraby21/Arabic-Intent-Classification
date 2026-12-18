from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.database.models import Experiment, ExperimentMetric, Prediction
from app.utils.time import utcnow


def _seed_predictions(session: Session) -> None:
    session.add_all(
        [
            Prediction(
                question="س1",
                predicted_intent="fact",
                explanation_ar="",
                method="zero_shot",
                model_id="m",
                processing_time_ms=10.0,
            ),
            Prediction(
                question="س2",
                predicted_intent="fact",
                explanation_ar="",
                method="zero_shot",
                model_id="m",
                processing_time_ms=30.0,
            ),
            Prediction(
                question="س3",
                predicted_intent="math",
                confidence=0.5,
                confidence_method="self_consistency",
                explanation_ar="",
                method="few_shot",
                model_id="m",
                processing_time_ms=20.0,
            ),
        ]
    )
    session.commit()


def _seed_experiment(session: Session) -> Experiment:
    experiment = Experiment(
        name="zero-shot baseline",
        method="zero_shot",
        dataset_name="sample_eval.jsonl",
        dataset_size=2,
        model_id="m",
        status="completed",
        completed_at=utcnow(),
    )
    experiment.metrics = ExperimentMetric(
        accuracy=0.5,
        macro_precision=0.5,
        macro_recall=0.5,
        macro_f1=0.5,
        weighted_f1=0.5,
        n_samples=2,
        labels=["a", "b"],
        confusion_matrix={"a": {"a": 1, "b": 0}, "b": {"a": 1, "b": 0}},
        per_class={
            "a": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1},
            "b": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1},
        },
    )
    session.add(experiment)
    session.commit()
    return experiment


def test_overview_on_empty_database(client: TestClient) -> None:
    body = client.get("/api/v1/analytics/overview").json()
    assert body["total_predictions"] == 0
    assert body["total_experiments"] == 0
    assert body["avg_processing_time_ms"] is None
    assert body["intent_distribution"] == []
    assert len(body["activity"]) == 7
    assert all(day["count"] == 0 for day in body["activity"])


def test_overview_computes_real_statistics(client: TestClient, db_session: Session) -> None:
    _seed_predictions(db_session)

    body = client.get("/api/v1/analytics/overview").json()
    assert body["total_predictions"] == 3
    assert body["predictions_last_7_days"] == 3
    assert body["avg_processing_time_ms"] == 20.0
    assert body["avg_confidence"] == 0.5

    intents = {row["intent"]: row for row in body["intent_distribution"]}
    assert intents["fact"]["count"] == 2
    assert intents["fact"]["label_ar"] == "حقيقة"
    assert intents["math"]["label_ar"] == "رياضيات"

    methods = {row["method"]: row for row in body["method_distribution"]}
    assert methods["zero_shot"]["count"] == 2
    assert methods["zero_shot"]["avg_processing_time_ms"] == 20.0
    assert methods["few_shot"]["avg_confidence"] == 0.5
    assert methods["zero_shot"]["avg_confidence"] is None


def test_intent_and_activity_endpoints(client: TestClient, db_session: Session) -> None:
    _seed_predictions(db_session)

    intents = client.get("/api/v1/analytics/intents").json()
    assert {row["intent"] for row in intents} == {"fact", "math"}

    activity = client.get("/api/v1/analytics/activity", params={"days": 3}).json()
    assert len(activity) == 3
    assert activity[-1]["count"] == 3


def test_experiment_comparison(client: TestClient, db_session: Session) -> None:
    _seed_experiment(db_session)

    rows = client.get("/api/v1/analytics/experiments").json()
    assert len(rows) == 1
    assert rows[0]["method"] == "zero_shot"
    assert rows[0]["accuracy"] == 0.5
    assert rows[0]["weighted_f1"] == 0.5
