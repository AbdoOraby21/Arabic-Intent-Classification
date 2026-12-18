from fastapi.testclient import TestClient

from app.api.deps import get_llm_service
from app.services.llm_service import LLMRequestError
from tests.fakes import intent_responder, json_intent, make_llm


def _predict(client: TestClient, question: str, method: str = "zero_shot"):
    return client.post("/api/v1/predict", json={"question": question, "method": method})


def test_zero_shot_prediction_is_returned_and_stored(
    client: TestClient, app, llm_client: TestClient
) -> None:
    app.dependency_overrides[get_llm_service] = lambda: make_llm(
        intent_responder({"عاصمة": "fact"})
    )

    response = _predict(client, "ما عاصمة المملكة المغربية؟")
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "ما عاصمة المملكة المغربية؟"
    assert body["predicted_intent"] == "fact"
    assert body["intent_label_ar"] == "حقيقة"
    assert body["confidence"] is None
    assert body["confidence_method"] is None
    assert body["explanation_ar"]
    assert body["method"] == "zero_shot"
    assert body["model_id"] == "fake-intent-model"
    assert body["processing_time_ms"] >= 0
    assert isinstance(body["id"], int)

    history = client.get("/api/v1/history").json()
    assert history["total"] == 1
    assert history["items"][0]["id"] == body["id"]


def test_few_shot_prediction_uses_examples(
    client: TestClient, app, llm_client: TestClient
) -> None:
    service = make_llm(intent_responder({"بعد المطر": "cause"}))
    app.dependency_overrides[get_llm_service] = lambda: service

    response = _predict(client, "لماذا يظهر قوس قزح بعد المطر؟", method="few_shot")
    assert response.status_code == 200
    assert response.json()["predicted_intent"] == "cause"
    prompt = service.provider.calls[0]
    assert "أمثلة توضيحية" in prompt


def test_confidence_is_reported_only_with_self_consistency(
    client: TestClient, app, llm_client: TestClient
) -> None:
    counter = {"calls": 0}

    def alternating(prompt: str) -> str:
        counter["calls"] += 1
        return json_intent("definition" if counter["calls"] % 2 else "fact")

    app.dependency_overrides[get_llm_service] = lambda: make_llm(
        alternating, samples=2
    )

    response = _predict(client, "ما هو النحو؟")
    assert response.status_code == 200
    body = response.json()
    assert body["confidence"] == 0.5
    assert body["confidence_method"] == "self_consistency"


def test_unparsable_model_output_returns_502_and_is_not_stored(
    client: TestClient, app, llm_client: TestClient
) -> None:
    app.dependency_overrides[get_llm_service] = lambda: make_llm(
        lambda prompt: "هذا ليس JSON"
    )

    response = _predict(client, "ما هو النحو؟")
    assert response.status_code == 502
    assert client.get("/api/v1/history").json()["total"] == 0


def test_unknown_intent_from_model_returns_502(
    client: TestClient, app, llm_client: TestClient
) -> None:
    app.dependency_overrides[get_llm_service] = lambda: make_llm(
        lambda prompt: json_intent("not-a-real-intent")
    )

    response = _predict(client, "ما هو النحو؟")
    assert response.status_code == 502


def test_provider_failure_returns_502(
    client: TestClient, app, llm_client: TestClient
) -> None:
    app.dependency_overrides[get_llm_service] = lambda: make_llm(
        lambda prompt: LLMRequestError("upstream down")
    )

    response = _predict(client, "ما هو النحو؟")
    assert response.status_code == 502


def test_request_validation(llm_client: TestClient) -> None:
    assert _predict(llm_client, "").status_code == 422
    assert _predict(llm_client, "   ").status_code == 422
    assert _predict(llm_client, "ا" * 2001).status_code == 422
    assert llm_client.post(
        "/api/v1/predict", json={"question": "سؤال", "method": "unsupported"}
    ).status_code == 422
