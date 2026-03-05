"""Public HTTP API.

Endpoints:
  POST /ingest        — multipart file upload (.txt / .md / .pdf / .docx)
  POST /ingest/text   — JSON body with raw text
  POST /ask           — JSON body with a question
  GET  /health        — liveness + minimal state report
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.dependencies import get_pipeline
from app.config import get_settings
from app.models.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    IngestResponse,
    IngestTextRequest,
    Source,
)
from app.rag.pipeline import RAGPipeline
from app.services.document_loader import UnsupportedFormatError, load_document
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


# --- /health ----------------------------------------------------------------


@router.get("/health", response_model=HealthResponse, tags=["meta"])
def health(pipeline: RAGPipeline = Depends(get_pipeline)) -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        llm_provider=pipeline.llm_name,
        embedding_model=settings.embedding_model,
        chunks_in_store=pipeline.store_size,
    )


# --- /ingest ----------------------------------------------------------------


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["ingest"],
    summary="Ingest a document via multipart file upload.",
)
async def ingest_file(
    file: UploadFile = File(..., description="Document to ingest (.txt/.md/.pdf/.docx)."),
    doc_id: str | None = Form(default=None, description="Optional doc identifier."),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IngestResponse:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        text = load_document(file.filename or "upload", content)
    except UnsupportedFormatError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    if not text.strip():
        raise HTTPException(
            status_code=422,
            detail="No extractable text was found in the document.",
        )

    result = pipeline.ingest(text=text, doc_id=doc_id or file.filename)
    return IngestResponse(
        doc_id=result.doc_id,
        chunks_ingested=result.chunks_ingested,
        total_chunks_in_store=result.total_chunks_in_store,
    )


@router.post(
    "/ingest/text",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["ingest"],
    summary="Ingest a document by passing its text directly.",
)
def ingest_text(
    body: IngestTextRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IngestResponse:
    result = pipeline.ingest(text=body.text, doc_id=body.doc_id)
    return IngestResponse(
        doc_id=result.doc_id,
        chunks_ingested=result.chunks_ingested,
        total_chunks_in_store=result.total_chunks_in_store,
    )


# --- /ask -------------------------------------------------------------------


@router.post("/ask", response_model=AskResponse, tags=["ask"])
def ask(
    body: AskRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> AskResponse:
    result = pipeline.ask(question=body.question, top_k=body.top_k)
    return AskResponse(
        answer=result.answer,
        sources=[
            Source(
                doc_id=s.doc_id,
                chunk_index=s.chunk_index,
                score=s.score,
                text=s.text,
            )
            for s in result.sources
        ],
    )
