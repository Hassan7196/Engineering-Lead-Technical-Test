"""Extract plain text from uploaded documents.

Supported formats:
  * .txt / .md / plain text uploads
  * .pdf (via pypdf — text-layer only; OCR is out of scope)
  * .docx (via python-docx)

Anything else raises UnsupportedFormatError, which the API layer turns into
a 415 response.
"""

from __future__ import annotations

import io
from pathlib import Path


class UnsupportedFormatError(ValueError):
    """Raised when we can't extract text from the given file."""


_TEXT_EXTS = {".txt", ".md", ".markdown", ".log", ".csv"}


def load_document(filename: str, content: bytes) -> str:
    """Return the text content of `filename` (raw bytes provided)."""
    ext = Path(filename).suffix.lower()

    if ext in _TEXT_EXTS or not ext:
        return _decode_text(content)
    if ext == ".pdf":
        return _load_pdf(content)
    if ext == ".docx":
        return _load_docx(content)

    raise UnsupportedFormatError(
        f"Unsupported file extension: '{ext}'. "
        "Supported: .txt, .md, .pdf, .docx"
    )


# --- format-specific loaders ------------------------------------------------


def _decode_text(content: bytes) -> str:
    # Try utf-8 first, then fall back to latin-1 which never errors.
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1", errors="replace")


def _load_pdf(content: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 — pypdf raises a variety of errors
            pages.append("")
    return "\n\n".join(p for p in pages if p.strip())


def _load_docx(content: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(content))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    # Include simple table cell text so tabular content isn't dropped.
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip():
                paragraphs.append(row_text)
    return "\n\n".join(paragraphs)
