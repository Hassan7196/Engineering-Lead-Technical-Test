"""FastAPI application entry point.

Run locally with:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import get_settings
from app.rag.pipeline import build_pipeline
from app.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the RAG pipeline once at startup, share it across all requests."""
    settings = get_settings()
    logger.info("Starting Document QA API")
    app.state.pipeline = build_pipeline(settings)
    logger.info("Pipeline ready (llm=%s)", app.state.pipeline.llm_name)
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Document QA API",
    description=(
        "A small RAG service: upload a document, then ask questions about "
        "its contents. See /docs for the interactive OpenAPI explorer."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {
        "service": "Document QA API",
        "docs": "/docs",
        "health": "/health",
    }
