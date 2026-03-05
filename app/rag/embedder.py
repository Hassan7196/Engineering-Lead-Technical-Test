"""Embedding model wrapper.

We use a small sentence-transformers bi-encoder (default all-MiniLM-L6-v2,
384-dim) because:

  * It runs CPU-only with no API key — important for evaluators reproducing
    the project without paid accounts.
  * It's small (~80 MB) and fast (~thousands of sentences/sec on CPU).
  * Vectors are L2-normalised so cosine and dot-product similarity coincide,
    which simplifies the FAISS index choice.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from app.utils.logger import get_logger

logger = get_logger(__name__)


class Embedder:
    """Thin wrapper around SentenceTransformer with L2-normalised output."""

    def __init__(self, model_name: str) -> None:
        logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)
        self._dim = self._model.get_sentence_embedding_dimension()
        logger.info("Embedding model ready (dim=%d)", self._dim)

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim), L2-normalised."""
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)


@lru_cache(maxsize=4)
def get_embedder(model_name: str) -> Embedder:
    """Module-level cache so reloading routes doesn't reload weights."""
    return Embedder(model_name)
