"""Aggregated API v1 router."""

from fastapi import APIRouter

from app.api import analytics, experiments, history, prediction

api_router = APIRouter()
api_router.include_router(prediction.router)
api_router.include_router(history.router)
api_router.include_router(experiments.router)
api_router.include_router(analytics.router)

__all__ = ["api_router"]
