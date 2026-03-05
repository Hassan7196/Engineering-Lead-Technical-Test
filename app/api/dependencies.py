"""FastAPI dependency providers.

A single RAGPipeline instance is built at startup and reused for the life of
the process. Routes get it injected via Depends(get_pipeline) — easy to swap
out for a test fixture.
"""

from __future__ import annotations

from fastapi import Request

from app.rag.pipeline import RAGPipeline


def get_pipeline(request: Request) -> RAGPipeline:
    """Return the pipeline attached to the FastAPI app state."""
    pipeline: RAGPipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:  # pragma: no cover — should never happen post-startup
        raise RuntimeError("RAG pipeline is not initialised")
    return pipeline
