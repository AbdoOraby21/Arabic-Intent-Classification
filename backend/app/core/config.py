"""Application configuration loaded from environment variables / .env file."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Arabic Intent AI backend.

    All values can be provided through environment variables or a local
    ``.env`` file. Unknown variables are ignored so the same environment can
    be shared with other tooling.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Arabic Intent AI"
    app_version: str = "1.0.0"
    environment: str = "development"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"

    # Infrastructure
    database_url: str = "sqlite:///./arabic_intent.db"
    cors_origins: str = "http://localhost:3000,http://localhost:5173"
    api_key: str | None = None

    # LLM provider
    llm_provider: str = "openai_compatible"
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=300, ge=1)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    llm_samples: int = Field(default=1, ge=1, le=10)

    # Classification
    few_shot_k: int = Field(default=4, ge=1, le=10)
    dataset_dir: str = "data"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def llm_configured(self) -> bool:
        """Whether the minimum LLM provider settings are present."""
        return bool(self.llm_model and self.llm_base_url)


@lru_cache
def get_settings() -> Settings:
    return Settings()
