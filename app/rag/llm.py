"""LLM provider abstraction.

Two implementations:

  * AnthropicLLM — used when ANTHROPIC_API_KEY is set. Sends a strict
    "answer only from the given context" prompt to Claude.
  * MockLLM — deterministic fallback that synthesises an answer from the
    retrieved chunks. It lets the pipeline (and its tests) run end-to-end
    with no API key, satisfying the assignment's "mocked LLM is allowed"
    clause.

Both implement a single `generate(question, context_chunks)` method.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.utils.logger import get_logger

logger = get_logger(__name__)


SYSTEM_PROMPT = (
    "You are a precise document question-answering assistant. "
    "Answer the user's question using ONLY the information in the "
    "provided context. If the context does not contain the answer, "
    "reply with: \"The document does not contain that information.\" "
    "Keep answers concise and quote short phrases from the document when "
    "helpful. Do not invent facts."
)


def _build_user_prompt(question: str, context_chunks: list[str]) -> str:
    context_block = "\n\n".join(
        f"[chunk {i + 1}]\n{c}" for i, c in enumerate(context_chunks)
    )
    return (
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above."
    )


# --- interface --------------------------------------------------------------


class LLM(ABC):
    name: str

    @abstractmethod
    def generate(self, question: str, context_chunks: list[str]) -> str: ...


# --- implementations --------------------------------------------------------


class AnthropicLLM(LLM):
    name = "anthropic"

    def __init__(self, api_key: str, model: str) -> None:
        # Imported lazily so the package is optional at runtime.
        from anthropic import Anthropic

        self._client = Anthropic(api_key=api_key)
        self._model = model

    def generate(self, question: str, context_chunks: list[str]) -> str:
        if not context_chunks:
            return "The document does not contain that information."
        message = self._client.messages.create(
            model=self._model,
            max_tokens=512,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": _build_user_prompt(question, context_chunks)}
            ],
        )
        # The SDK returns content as a list of blocks; concatenate text blocks.
        parts = [b.text for b in message.content if getattr(b, "type", None) == "text"]
        return "".join(parts).strip()


class MockLLM(LLM):
    """Deterministic fallback. Returns the most relevant chunk verbatim
    (truncated) prefixed with a short header — enough to demonstrate that
    retrieval is wired up correctly without calling an external service."""

    name = "mock"

    def generate(self, question: str, context_chunks: list[str]) -> str:
        if not context_chunks:
            return "The document does not contain that information."
        top = context_chunks[0].strip().replace("\n", " ")
        snippet = top if len(top) <= 400 else top[:400].rsplit(" ", 1)[0] + "…"
        return f"[mock LLM] Based on the document: {snippet}"


# --- factory ----------------------------------------------------------------


def build_llm(api_key: str, model: str) -> LLM:
    """Choose a provider based on configuration."""
    if api_key:
        logger.info("Using Anthropic LLM (model=%s)", model)
        return AnthropicLLM(api_key=api_key, model=model)
    logger.info("No ANTHROPIC_API_KEY set — using MockLLM fallback")
    return MockLLM()
