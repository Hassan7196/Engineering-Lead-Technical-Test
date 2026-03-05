"""RAG pipeline orchestration.

Wires the four building blocks together:

    text --chunker--> chunks --embedder--> vectors --store--> index
    question --embedder--> q-vec --store.search--> top-k chunks --llm--> answer

Kept intentionally thin — each step is a method on a dedicated component, so
swapping FAISS for pgvector, or the bi-encoder for an API embedder, is a
one-line change in the factory below.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from app.config import Settings
from app.rag.chunker import TextChunker
from app.rag.embedder import Embedder, get_embedder
from app.rag.llm import LLM, build_llm
from app.rag.vector_store import SearchResult, StoredChunk, VectorStore
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class IngestResult:
    doc_id: str
    chunks_ingested: int
    total_chunks_in_store: int


@dataclass
class AskResult:
    answer: str
    sources: list[SearchResult]


class RAGPipeline:
    """Container that owns the four components and exposes ingest / ask."""

    def __init__(
        self,
        chunker: TextChunker,
        embedder: Embedder,
        vector_store: VectorStore,
        llm: LLM,
        default_top_k: int,
    ) -> None:
        self._chunker = chunker
        self._embedder = embedder
        self._store = vector_store
        self._llm = llm
        self._default_top_k = default_top_k

    # ------------------------------------------------------------------ ingest

    def ingest(self, text: str, doc_id: str | None = None) -> IngestResult:
        doc_id = doc_id or str(uuid.uuid4())
        chunks = self._chunker.split(text)
        if not chunks:
            logger.warning("Ingest called with empty text (doc_id=%s)", doc_id)
            return IngestResult(
                doc_id=doc_id,
                chunks_ingested=0,
                total_chunks_in_store=self._store.size,
            )

        vectors = self._embedder.embed([c.text for c in chunks])
        records = [
            StoredChunk(doc_id=doc_id, chunk_index=c.index, text=c.text)
            for c in chunks
        ]
        self._store.add(vectors, records)
        logger.info("Ingested %d chunks for doc_id=%s", len(chunks), doc_id)
        return IngestResult(
            doc_id=doc_id,
            chunks_ingested=len(chunks),
            total_chunks_in_store=self._store.size,
        )

    # --------------------------------------------------------------------- ask

    def ask(self, question: str, top_k: int | None = None) -> AskResult:
        k = top_k or self._default_top_k
        if self._store.size == 0:
            return AskResult(
                answer=(
                    "No documents have been ingested yet. "
                    "Call POST /ingest first."
                ),
                sources=[],
            )

        q_vec = self._embedder.embed([question])[0]
        results = self._store.search(q_vec, top_k=k)
        answer = self._llm.generate(
            question=question,
            context_chunks=[r.text for r in results],
        )
        return AskResult(answer=answer, sources=results)

    # --------------------------------------------------------------- accessors

    @property
    def llm_name(self) -> str:
        return self._llm.name

    @property
    def store_size(self) -> int:
        return self._store.size


# --- factory ----------------------------------------------------------------


def build_pipeline(settings: Settings) -> RAGPipeline:
    """Construct a pipeline from settings. Used once at app startup."""
    embedder = get_embedder(settings.embedding_model)
    return RAGPipeline(
        chunker=TextChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ),
        embedder=embedder,
        vector_store=VectorStore(dim=embedder.dim),
        llm=build_llm(settings.anthropic_api_key, settings.anthropic_model),
        default_top_k=settings.top_k,
    )
