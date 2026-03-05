"""In-memory vector store backed by FAISS IndexFlatIP.

Why IndexFlatIP and not an ANN index?
  * The embedder L2-normalises, so inner-product == cosine similarity.
  * For the document sizes this assignment targets (single docs, thousands
    of chunks), brute-force IP is fast enough and gives exact results.
  * An ANN index (IVF, HNSW) would be the natural production swap; the
    interface here doesn't change.

State is kept process-local; persistence would be added by serialising the
faiss index + the parallel `_records` list to disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

import faiss
import numpy as np


@dataclass(frozen=True)
class StoredChunk:
    doc_id: str
    chunk_index: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    chunk_index: int
    text: str
    score: float


class VectorStore:
    """Thread-safe in-memory FAISS-backed store."""

    def __init__(self, dim: int) -> None:
        self._dim = dim
        self._index = faiss.IndexFlatIP(dim)
        self._records: list[StoredChunk] = []
        self._lock = Lock()

    @property
    def size(self) -> int:
        return len(self._records)

    @property
    def dim(self) -> int:
        return self._dim

    def add(
        self,
        embeddings: np.ndarray,
        chunks: list[StoredChunk],
    ) -> None:
        """Insert vectors and their parallel chunk records."""
        if embeddings.shape[0] == 0:
            return
        if embeddings.shape[0] != len(chunks):
            raise ValueError("embeddings and chunks must have equal length")
        if embeddings.shape[1] != self._dim:
            raise ValueError(
                f"embedding dim mismatch: expected {self._dim}, got {embeddings.shape[1]}"
            )
        with self._lock:
            self._index.add(embeddings)
            self._records.extend(chunks)

    def search(self, query: np.ndarray, top_k: int) -> list[SearchResult]:
        """Return the top_k most similar chunks for a single query vector."""
        if self.size == 0:
            return []
        if query.ndim == 1:
            query = query.reshape(1, -1)
        k = min(top_k, self.size)
        with self._lock:
            scores, indices = self._index.search(query, k)
            results: list[SearchResult] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:  # faiss returns -1 for empty slots
                    continue
                rec = self._records[idx]
                results.append(
                    SearchResult(
                        doc_id=rec.doc_id,
                        chunk_index=rec.chunk_index,
                        text=rec.text,
                        score=float(score),
                    )
                )
            return results

    def reset(self) -> None:
        """Drop all stored vectors. Used by tests."""
        with self._lock:
            self._index = faiss.IndexFlatIP(self._dim)
            self._records.clear()
