"""Arabic Intent AI backend application factory."""

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import api_router
from app.core.config import Settings, get_settings
from app.core.security import require_api_key
from app.database.connection import create_tables
from app.services.llm_service import LLMOutputError, LLMRequestError
from app.utils.logging import configure_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    create_tables()
    logger.info("Database tables ready")
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Arabic Question Intent Classification API. Classifies Modern "
            "Standard Arabic questions with zero-shot and few-shot LLM "
            "prompting, runs dataset-based evaluations and exposes stored "
            "history and analytics."
        ),
        lifespan=lifespan,
        openapi_tags=[
            {"name": "Health", "description": "Service health and configuration status."},
            {"name": "Prediction", "description": "Classify a single Arabic question."},
            {"name": "History", "description": "Stored prediction history."},
            {"name": "Experiments", "description": "Dataset-based evaluation runs."},
            {"name": "Analytics", "description": "Statistics over stored data."},
        ],
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(LLMRequestError)
    async def llm_request_error(_: Request, exc: LLMRequestError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @application.exception_handler(LLMOutputError)
    async def llm_output_error(_: Request, exc: LLMOutputError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @application.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    @application.get(
        "/health",
        tags=["Health"],
        summary="Health check",
        description="Reports service liveness and whether an LLM provider is configured.",
    )
    def health(settings: Settings = Depends(get_settings)) -> dict:
        return {
            "status": "ok",
            "app": settings.app_name,
            "version": settings.app_version,
            "llm_configured": settings.llm_configured,
        }

    application.include_router(
        api_router,
        prefix=settings.api_v1_prefix,
        dependencies=[Depends(require_api_key)],
    )
    return application


app = create_app()
