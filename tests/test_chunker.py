"""Unit tests for the text chunker."""

from app.rag.chunker import TextChunker


def test_short_text_produces_single_chunk():
    text = "This is one short paragraph."
    chunks = TextChunker(chunk_size=200, chunk_overlap=20).split(text)
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert text in chunks[0].text


def test_long_text_is_split_into_multiple_chunks():
    paragraph = "Sentence. " * 200  # ~2000 chars
    chunks = TextChunker(chunk_size=300, chunk_overlap=50).split(paragraph)
    assert len(chunks) > 1
    # Indices are monotonic starting at 0.
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_overlap_carries_context_between_chunks():
    text = "AAA " * 100 + "BBB " * 100
    chunks = TextChunker(chunk_size=200, chunk_overlap=40).split(text)
    # Some chunk after the first should contain content from before its
    # nominal start due to the overlap.
    assert len(chunks) >= 2
    assert any("AAA" in c.text and "BBB" in c.text for c in chunks[1:])


def test_overlap_must_be_smaller_than_chunk_size():
    try:
        TextChunker(chunk_size=100, chunk_overlap=200)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_empty_text_returns_no_chunks():
    assert TextChunker(chunk_size=100, chunk_overlap=10).split("   ") == []
