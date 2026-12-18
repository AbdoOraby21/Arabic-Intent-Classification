from pathlib import Path

from fastapi.testclient import TestClient

from app.api.deps import get_llm_service
from app.services.llm_service import LLMRequestError
from tests.fakes import intent_responder, make_llm

INLINE_SAMPLES = [
    {"question": "case-alpha ما هو النحو؟", "intent": "definition"},
    {"question": "case-beta ما عاصمة المغرب؟", "intent": "fact"},
    {"question": "case-gamma ما هو الذكاء الاصطناعي؟", "intent": "definition"},
    {"question": "case-delta احسب 2 + 2", "intent": "math"},
]

RESPONDER = intent_responder(
    {
        "case-alpha": "definition",
        "case-beta": "fact",
        "case-gamma": "fact",
        "case-delta": "math",
    }
)


def _run(client: TestClient, payload: dict):
    return client.post("/api/v1/experiments/run", json=payload)


def test_inline_experiment_computes_and_stores_metrics(
    client: TestClient, app, llm_client: TestClient
) -> None:
    app.dependency_overrides[get_llm_service] = lambda: make_llm(RESPONDER)

    response = _run(
        client,
        {"name": "inline run", "method": "zero_shot", "samples": INLINE_SAMPLES},
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["status"] == "completed"
    assert body["method"] == "zero_shot"
    assert body["dataset_name"] == "inline"
    assert body["dataset_size"] == 4
    assert body["model_id"] == "fake-intent-model"
    assert body["duration_ms"] is not None

    metrics = body["metrics"]
    assert metrics["n_samples"] == 4
    assert metrics["accuracy"] == 0.75
    assert metrics["macro_precision"] == 0.8333
    assert metrics["macro_recall"] == 0.8333
    assert metrics["macro_f1"] == 0.7778
    assert metrics["weighted_f1"] == 0.75
    assert metrics["per_class"]["definition"]["support"] == 2
    assert metrics["per_class"]["definition"]["recall"] == 0.5
    assert metrics["confusion_matrix"]["definition"]["fact"] == 1

    stored = client.get(f"/api/v1/experiments/{body['id']}").json()
    assert stored["metrics"]["accuracy"] == 0.75

    assert client.get("/api/v1/history").json()["total"] == 0


def test_few_shot_experiment(client: TestClient, app, llm_client: TestClient) -> None:
    service = make_llm(intent_responder({}, default="other"))
    app.dependency_overrides[get_llm_service] = lambda: service

    response = _run(
        client,
        {
            "method": "few_shot",
            "samples": [
                {"question": "case-one سؤال أول", "intent": "other"},
                {"question": "case-two سؤال ثانٍ", "intent": "other"},
            ],
        },
    )
    assert response.status_code == 200
    assert response.json()["metrics"]["accuracy"] == 1.0
    assert "أمثلة توضيحية" in service.provider.calls[0]


def test_dataset_path_experiment(
    client: TestClient, app, llm_client: TestClient, tmp_path: Path
) -> None:
    dataset = tmp_path / "mini.jsonl"
    dataset.write_text(
        '{"question": "case-x سؤال", "intent": "fact"}\n'
        '{"question": "case-y سؤال", "intent": "other"}\n',
        encoding="utf-8",
    )
    app.dependency_overrides[get_llm_service] = lambda: make_llm(
        intent_responder({"case-x": "fact", "case-y": "fact"})
    )

    response = _run(client, {"method": "zero_shot", "dataset_path": "mini.jsonl"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["dataset_name"] == "mini.jsonl"
    assert body["dataset_size"] == 2
    assert body["metrics"]["accuracy"] == 0.5


def test_dataset_path_traversal_is_rejected(
    client: TestClient, app, llm_client: TestClient
) -> None:
    app.dependency_overrides[get_llm_service] = lambda: make_llm()
    response = _run(client, {"dataset_path": "../outside.jsonl"})
    assert response.status_code == 400


def test_missing_dataset_returns_400(
    client: TestClient, app, llm_client: TestClient
) -> None:
    app.dependency_overrides[get_llm_service] = lambda: make_llm()
    response = _run(client, {"dataset_path": "missing.jsonl"})
    assert response.status_code == 400


def test_malformed_dataset_returns_400(
    client: TestClient, app, llm_client: TestClient, tmp_path: Path
) -> None:
    (tmp_path / "bad.jsonl").write_text(
        '{"question": 123, "intent": "fact"}\n', encoding="utf-8"
    )
    app.dependency_overrides[get_llm_service] = lambda: make_llm()

    response = _run(client, {"dataset_path": "bad.jsonl"})
    assert response.status_code == 400


def test_empty_dataset_returns_400(
    client: TestClient, app, llm_client: TestClient, tmp_path: Path
) -> None:
    (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")
    app.dependency_overrides[get_llm_service] = lambda: make_llm()

    response = _run(client, {"dataset_path": "empty.jsonl"})
    assert response.status_code == 400


def test_save_predictions_links_history_to_experiment(
    client: TestClient, app, llm_client: TestClient
) -> None:
    app.dependency_overrides[get_llm_service] = lambda: make_llm(RESPONDER)

    response = _run(
        client,
        {
            "method": "zero_shot",
            "samples": INLINE_SAMPLES[:2],
            "save_predictions": True,
        },
    )
    assert response.status_code == 200
    experiment_id = response.json()["id"]

    history = client.get("/api/v1/history").json()
    assert history["total"] == 2
    assert all(item["experiment_id"] == experiment_id for item in history["items"])


def test_failed_experiment_is_recorded(
    client: TestClient, app, llm_client: TestClient
) -> None:
    app.dependency_overrides[get_llm_service] = lambda: make_llm(
        lambda prompt: LLMRequestError("provider exploded")
    )

    response = _run(client, {"method": "zero_shot", "samples": INLINE_SAMPLES[:1]})
    assert response.status_code == 502

    experiments = client.get("/api/v1/experiments").json()
    assert len(experiments) == 1
    assert experiments[0]["status"] == "failed"
    assert "provider exploded" in experiments[0]["error_message"]
    assert experiments[0]["metrics"] is None


def test_list_filter_and_delete_experiment(
    client: TestClient, app, llm_client: TestClient
) -> None:
    app.dependency_overrides[get_llm_service] = lambda: make_llm(RESPONDER)
    created = _run(
        client, {"method": "zero_shot", "samples": INLINE_SAMPLES[:1]}
    ).json()

    assert len(client.get("/api/v1/experiments").json()) == 1
    assert len(client.get("/api/v1/experiments", params={"method": "few_shot"}).json()) == 0

    assert client.delete(f"/api/v1/experiments/{created['id']}").status_code == 204
    assert client.get(f"/api/v1/experiments/{created['id']}").status_code == 404
    assert client.delete(f"/api/v1/experiments/{created['id']}").status_code == 404


def test_experiment_requires_configured_llm(client: TestClient) -> None:
    response = _run(client, {"method": "zero_shot", "samples": INLINE_SAMPLES[:1]})
    assert response.status_code == 503


def test_experiment_payload_validation(llm_client: TestClient) -> None:
    assert _run(llm_client, {"method": "zero_shot"}).status_code == 422
    assert (
        _run(
            llm_client,
            {"method": "zero_shot", "samples": INLINE_SAMPLES, "dataset_path": "x.jsonl"},
        ).status_code
        == 422
    )
    assert (
        _run(
            llm_client, {"method": "zero_shot", "samples": INLINE_SAMPLES, "limit": 0}
        ).status_code
        == 422
    )
    assert (
        _run(
            llm_client, {"method": "zero_shot", "samples": [{"question": "", "intent": "x"}]}
        ).status_code
        == 422
    )
