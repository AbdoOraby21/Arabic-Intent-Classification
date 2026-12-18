from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.database.models import Prediction
from app.utils.time import utcnow


def _seed(session: Session) -> list[Prediction]:
    now = utcnow()
    rows = [
        Prediction(
            question="ما هو الذكاء الاصطناعي؟",
            predicted_intent="definition",
            confidence=None,
            explanation_ar="تعريف",
            method="zero_shot",
            model_id="model-a",
            processing_time_ms=10.0,
            created_at=now - timedelta(days=2),
        ),
        Prediction(
            question="ما عاصمة المغرب؟",
            predicted_intent="fact",
            confidence=0.75,
            confidence_method="self_consistency",
            explanation_ar="معلومة",
            method="few_shot",
            model_id="model-a",
            processing_time_ms=20.0,
            created_at=now - timedelta(days=1),
        ),
        Prediction(
            question="احسب 2 + 2",
            predicted_intent="math",
            confidence=None,
            explanation_ar="حساب",
            method="zero_shot",
            model_id="model-a",
            processing_time_ms=30.0,
            created_at=now,
        ),
    ]
    session.add_all(rows)
    session.commit()
    return rows


def test_pagination_and_ordering(client: TestClient, db_session: Session) -> None:
    _seed(db_session)

    first = client.get("/api/v1/history", params={"page": 1, "page_size": 2}).json()
    assert first["total"] == 3
    assert first["pages"] == 2
    assert len(first["items"]) == 2
    assert first["items"][0]["predicted_intent"] == "math"

    second = client.get("/api/v1/history", params={"page": 2, "page_size": 2}).json()
    assert len(second["items"]) == 1
    assert second["items"][0]["predicted_intent"] == "definition"


def test_search_and_filters(client: TestClient, db_session: Session) -> None:
    _seed(db_session)

    assert client.get("/api/v1/history", params={"q": "عاصمة"}).json()["total"] == 1
    assert client.get("/api/v1/history", params={"intent": "fact"}).json()["total"] == 1
    assert client.get("/api/v1/history", params={"method": "few_shot"}).json()["total"] == 1
    assert client.get("/api/v1/history", params={"min_confidence": 0.5}).json()["total"] == 1
    date_from = (utcnow() - timedelta(days=1, hours=1)).isoformat()
    assert client.get(
        "/api/v1/history", params={"date_from": date_from}
    ).json()["total"] == 2


def test_wildcard_characters_are_treated_literally(
    client: TestClient, db_session: Session
) -> None:
    _seed(db_session)
    assert client.get("/api/v1/history", params={"q": "%"}).json()["total"] == 0


def test_invalid_date_range_returns_400(client: TestClient) -> None:
    response = client.get(
        "/api/v1/history",
        params={"date_from": "2026-01-02T00:00:00", "date_to": "2026-01-01T00:00:00"},
    )
    assert response.status_code == 400


def test_get_and_delete_prediction(client: TestClient, db_session: Session) -> None:
    rows = _seed(db_session)

    found = client.get(f"/api/v1/history/{rows[0].id}")
    assert found.status_code == 200
    assert found.json()["intent_label_ar"] == "تعريف"
    assert client.get("/api/v1/history/9999").status_code == 404

    assert client.delete(f"/api/v1/history/{rows[0].id}").status_code == 204
    assert client.delete(f"/api/v1/history/{rows[0].id}").status_code == 404
    assert client.get("/api/v1/history").json()["total"] == 2
