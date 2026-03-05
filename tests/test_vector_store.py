"""Unit tests for the FAISS-backed vector store."""

import numpy as np

from app.rag.vector_store import StoredChunk, VectorStore


def _normalised(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / norms).astype(np.float32)


def test_add_and_search_returns_most_similar_chunk():
    store = VectorStore(dim=3)
    vectors = _normalised(
        np.array(
            [
                [1.0, 0.0, 0.0],  # chunk A
                [0.0, 1.0, 0.0],  # chunk B
                [0.0, 0.0, 1.0],  # chunk C
            ]
        )
    )
    chunks = [
        StoredChunk(doc_id="d", chunk_index=i, text=t)
        for i, t in enumerate(["A", "B", "C"])
    ]
    store.add(vectors, chunks)

    query = _normalised(np.array([[0.9, 0.1, 0.0]]))[0]
    results = store.search(query, top_k=2)

    assert len(results) == 2
    assert results[0].text == "A"
    assert results[0].score > results[1].score


def test_search_on_empty_store_returns_empty():
    assert VectorStore(dim=4).search(np.zeros(4, dtype=np.float32), top_k=5) == []


def test_dim_mismatch_raises():
    store = VectorStore(dim=3)
    try:
        store.add(np.zeros((1, 5), dtype=np.float32), [StoredChunk("d", 0, "x")])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_top_k_capped_at_store_size():
    store = VectorStore(dim=2)
    vecs = _normalised(np.array([[1.0, 0.0], [0.0, 1.0]]))
    store.add(vecs, [StoredChunk("d", 0, "A"), StoredChunk("d", 1, "B")])
    results = store.search(vecs[0], top_k=100)
    assert len(results) == 2
