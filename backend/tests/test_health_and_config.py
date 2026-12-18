import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.services.llm_service import (
    LLMNotConfiguredError,
    OpenAICompatibleProvider,
    create_provider,
)


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"]
    assert body["llm_configured"] is False


def test_predict_returns_503_when_provider_is_not_configured(client: TestClient) -> None:
    response = client.post("/api/v1/predict", json={"question": "ما هو النحو؟"})
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]


def test_create_provider_requires_base_url_and_model() -> None:
    with pytest.raises(LLMNotConfiguredError):
        create_provider(Settings(_env_file=None, llm_base_url=None, llm_model=None))


def test_create_provider_returns_openai_compatible_provider() -> None:
    settings = Settings(
        _env_file=None,
        llm_base_url="http://localhost:8000/v1",
        llm_model="my-model",
        llm_api_key="secret",
    )
    provider = create_provider(settings)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.model_id == "my-model"
    assert provider.base_url == "http://localhost:8000/v1"


def test_create_provider_rejects_unknown_provider() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="unknown",
        llm_base_url="http://localhost:8000/v1",
        llm_model="m",
    )
    with pytest.raises(LLMNotConfiguredError):
        create_provider(settings)


def test_api_key_protection(client: TestClient, app, settings: Settings) -> None:
    app.dependency_overrides[get_settings] = lambda: settings.model_copy(
        update={"api_key": "secret-key"}
    )

    assert client.get("/api/v1/history").status_code == 401
    assert client.get("/api/v1/history", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/v1/history", headers={"X-API-Key": "secret-key"}).status_code == 200
    assert client.get("/health").status_code == 200
