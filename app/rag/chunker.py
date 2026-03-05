"""Text chunking.

We use a simple recursive separator splitter rather than a token-aware one to
keep dependencies light. It splits on paragraph → line → sentence → word
boundaries until each piece fits within the target size, then re-joins with
overlap to preserve context across chunk boundaries.

For most prose documents this produces semantically coherent chunks that work
well with bi-encoder embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass


# Separator priority — try the strongest semantic break first, fall back to
# weaker ones for very dense text. Empty string is the final fallback
# (character-level).
_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


@dataclass(frozen=True)
class Chunk:
    """A single chunk plus its position inside the source document."""

    text: str
    index: int


class TextChunker:
    """Recursive character splitter with overlap."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[Chunk]:
        """Return ordered Chunks covering the input text."""
        text = text.strip()
        if not text:
            return []

        pieces = self._split_recursive(text, _SEPARATORS)
        merged = self._merge_with_overlap(pieces)
        return [Chunk(text=t, index=i) for i, t in enumerate(merged)]

    # ------------------------------------------------------------------

    def _split_recursive(self, text: str, separators: tuple[str, ...]) -> list[str]:
        """Split `text` into pieces small enough to merge under chunk_size."""
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            # Hard character split as the last resort.
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        sep, *rest = separators
        if sep == "":
            return self._split_recursive(text, ())

        parts = text.split(sep)
        out: list[str] = []
        for part in parts:
            piece = part if sep == "" else part + sep
            if len(piece) <= self.chunk_size:
                out.append(piece)
            else:
                out.extend(self._split_recursive(piece, tuple(rest)))
        return out

    def _merge_with_overlap(self, pieces: list[str]) -> list[str]:
        """Greedily pack pieces into chunks, then add tail-overlap between them."""
        chunks: list[str] = []
        buf = ""
        for piece in pieces:
            if not piece:
                continue
            if len(buf) + len(piece) <= self.chunk_size:
                buf += piece
            else:
                if buf:
                    chunks.append(buf.strip())
                # A single piece may exceed chunk_size if separators failed —
                # in that case it becomes its own chunk.
                buf = piece
        if buf:
            chunks.append(buf.strip())

        if self.chunk_overlap == 0 or len(chunks) <= 1:
            return chunks

        # Prepend a tail-slice of chunk i-1 onto chunk i for context overlap.
        overlapped: list[str] = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-self.chunk_overlap :]
            overlapped.append((tail + " " + chunks[i]).strip())
        return overlapped
