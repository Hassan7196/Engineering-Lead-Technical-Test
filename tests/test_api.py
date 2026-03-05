"""End-to-end API tests.

These exercise the full ingest → embed → store → retrieve → LLM path with
the MockLLM, so no external services or API keys are required. A real
sentence-transformer model IS loaded (weights are cached after first run).
"""

import io

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    # TestClient triggers FastAPI's lifespan, which builds the pipeline.
    with TestClient(app) as c:
        yield c


def test_health_reports_mock_llm(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    # No API key in CI → MockLLM should be selected.
    assert body["llm_provider"] == "mock"


def test_ingest_text_then_ask_returns_relevant_source(client: TestClient):
    text = (
        "Our refund policy: customers may request a full refund within 30 "
        "days of purchase, provided the item is unused. After 30 days, only "
        "store credit is offered.\n\n"
        "Shipping: orders ship within 2 business days. International "
        "shipping takes 7-14 days."
    )
    response = client.post("/ingest/text", json={"text": text, "doc_id": "policy"})
    assert response.status_code == 201
    body = response.json()
    assert body["doc_id"] == "policy"
    assert body["chunks_ingested"] >= 1

    response = client.post("/ask", json={"question": "What is the refund policy?"})
    assert response.status_code == 200
    body = response.json()
    assert body["sources"], "expected at least one retrieved source"
    # The most relevant chunk should mention refunds.
    top_text = body["sources"][0]["text"].lower()
    assert "refund" in top_text
    # The mock LLM echoes the top chunk, so the answer mentions refunds too.
    assert "refund" in body["answer"].lower()


def test_ingest_file_upload_txt(client: TestClient):
    content = b"FastAPI makes building APIs straightforward and pleasant."
    files = {"file": ("note.txt", io.BytesIO(content), "text/plain")}
    response = client.post("/ingest", files=files)
    assert response.status_code == 201
    body = response.json()
    assert body["chunks_ingested"] == 1


def test_unsupported_file_extension_returns_415(client: TestClient):
    files = {"file": ("a.weird", io.BytesIO(b"data"), "application/octet-stream")}
    response = client.post("/ingest", files=files)
    assert response.status_code == 415


def test_empty_question_is_rejected(client: TestClient):
    response = client.post("/ask", json={"question": ""})
    # Pydantic enforces min_length=1 → 422 from FastAPI.
    assert response.status_code == 422
