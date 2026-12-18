"""Shared FastAPI dependencies."""

from fastapi import Depends, HTTPException, status

from app.core.config import Settings, get_settings
from app.data.taxonomy import DEFAULT_TAXONOMY, IntentTaxonomy
from app.database.connection import get_db
from app.services.llm_service import LLMNotConfiguredError, LLMService, create_provider

__all__ = ["get_db", "get_llm_service", "get_settings", "get_taxonomy"]


def get_taxonomy() -> IntentTaxonomy:
    return DEFAULT_TAXONOMY


def get_llm_service(settings: Settings = Depends(get_settings)) -> LLMService:
    try:
        provider = create_provider(settings)
    except LLMNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return LLMService(
        provider,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        samples=settings.llm_samples,
    )
