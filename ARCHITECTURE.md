# Architecture

This document explains how the Document QA API is put together, why the pieces fit the way they do, and what would need to change to run it for real users at scale.

## 1. System overview

The service is a single FastAPI process backed by an in-memory FAISS index and a swappable LLM provider. There is no database, no message queue, and no background worker — everything happens inline on the request thread.

```
                          ┌──────────────────┐
                          │   FastAPI app    │
                          │  (app/main.py)   │
                          └────────┬─────────┘
                                   │
       ┌───────────────────────────┼─────────────────────────┐
       │                           │                         │
       ▼                           ▼                         ▼
  POST /ingest               POST /ingest/text          POST /ask
  (multipart file)              (JSON text)              (JSON question)
       │                           │                         │
       │   ┌───────────────────────┘                         │
       ▼   ▼                                                 ▼
 ┌─────────────────┐                              ┌──────────────────┐
 │ Document loader │                              │  RAG pipeline    │
 │  (txt/pdf/docx) │                              │  .ask(question)  │
 └────────┬────────┘                              └────────┬─────────┘
          ▼                                                │
 ┌─────────────────────────────────────────────────────────┼───────────┐
 │                       RAG pipeline                      │           │
 │                                                         ▼           │
 │   text → Chunker → Embedder → VectorStore  ◀──── query embedding    │
 │                                    │                                │
 │                                    └──── top-k chunks ──► LLM ──► answer
 └─────────────────────────────────────────────────────────────────────┘
```

Each box maps to one module under `app/rag/`. The pipeline owns the four building blocks; routes only know about the pipeline.

## 2. Module responsibilities

| Module                          | Job                                                                                   |
| ------------------------------- | ------------------------------------------------------------------------------------- |
| `app/config.py`                 | Typed settings, loaded once and cached. All knobs are env-driven.                     |
| `app/utils/logger.py`           | One-line logger factory. Single handler per logger name.                              |
| `app/services/document_loader.py` | Extract plain text from uploaded bytes. Routing by file extension.                  |
| `app/rag/chunker.py`            | Recursive separator splitter with tail-overlap. Pure Python, no extra deps.           |
| `app/rag/embedder.py`           | Wraps a `SentenceTransformer`. Normalises vectors so cosine = dot product.            |
| `app/rag/vector_store.py`       | Thread-safe `IndexFlatIP` + parallel chunk-metadata list. Single `add` / `search`.    |
| `app/rag/llm.py`                | `LLM` ABC + `AnthropicLLM` + `MockLLM` + factory.                                     |
| `app/rag/pipeline.py`           | Orchestrates `chunk → embed → store` and `embed → search → llm`.                      |
| `app/api/routes.py`             | Translates HTTP concerns to pipeline calls. Maps domain errors to HTTP codes.         |
| `app/api/dependencies.py`       | Provides the pipeline singleton via FastAPI's DI.                                     |
| `app/main.py`                   | Builds the pipeline once at startup and registers routes.                             |

The dependency direction is one-way: `api` depends on `rag`, `rag` depends on nothing application-specific. That makes each piece easy to unit-test in isolation.

## 3. The RAG pipeline, step by step

**Chunking.** A recursive separator splitter (`\n\n` → `\n` → `. ` → ` ` → char) packs text into chunks that respect natural boundaries when possible. Tail-overlap is added between adjacent chunks so a sentence that straddles a boundary still appears once intact for retrieval. Defaults: 800 characters / 120 overlap — comfortably below the context window of small bi-encoders and well-sized for prose.

**Embedding.** `all-MiniLM-L6-v2` produces 384-dim vectors, L2-normalised. Chosen over a hosted embedding API because (a) it removes the paid-account dependency the assignment flags, and (b) MiniLM's quality is sufficient for the document sizes this exercise targets.

**Vector store.** FAISS `IndexFlatIP` gives exact inner-product search. With normalised vectors this is mathematically equivalent to cosine similarity. For the scale we target (a single process, single user, thousands of chunks) exact search is faster than the index-build/query overhead of an ANN structure and gives perfect recall. A parallel `_records` list keeps `(doc_id, chunk_index, text)` metadata aligned with index positions.

**Retrieval.** Single query vector → `top_k` chunks ordered by score. No re-ranking, no MMR, no metadata filtering — those are listed in §6 as production improvements.

**Generation.** The retrieved chunks are formatted into a context block and sent to the LLM with a system prompt that forbids speculation: "If the context does not contain the answer, say so." Sources are returned alongside the answer so a caller can verify the model's claims.

## 4. Request lifecycles

### `POST /ingest` (file upload)

1. FastAPI parses the multipart form.
2. The document loader inspects the filename extension and extracts text (`pypdf`, `python-docx`, or direct decode).
3. The pipeline chunks the text, embeds the chunks, and writes both to the in-memory store.
4. The response reports the doc id, number of new chunks, and total store size.

### `POST /ask`

1. The question is embedded with the same model used for ingestion.
2. FAISS returns the top-K chunks by similarity.
3. The LLM is asked to answer using only those chunks as context.
4. The answer plus the source chunks (text, score, doc id, chunk index) are returned together.

## 5. Design decisions, and what was *not* done

* **Single-process, in-memory state.** The assignment explicitly says not to overengineer. A real persistence layer would be the first thing to add (see §6), but for an evaluation that's "does the pipeline work end-to-end?", in-memory is the right scope.
* **Mock LLM as a first-class implementation.** The assignment lists "mocked LLM" as an acceptable choice. Rather than gate the service behind an Anthropic key, the mock is always available and selected automatically when no key is configured. It echoes the top retrieved chunk so reviewers can see retrieval quality directly.
* **No async wrappers around the model.** `sentence_transformers.encode` and FAISS are CPU-bound and not asyncio-friendly. Wrapping them in `run_in_executor` is correct for production throughput but unnecessary for a single-user demo. The endpoints are still declared `async`/`def` appropriately; FastAPI runs the sync `/ask` and `/ingest/text` paths in a worker thread automatically.
* **Two ingest endpoints.** `POST /ingest` for files, `POST /ingest/text` for raw text. Cleaner than one polymorphic endpoint with conditional content-type parsing.
* **Sources returned with every answer.** Lets the caller audit the model. Cheap to include and a strong default for any RAG system.

## 6. Improvements for production scale

These are the changes I'd make to take this service from "works on my laptop" to "production at scale". They're ordered by what I think the marginal user would feel first.

**Persistence and multi-tenancy.** The in-memory store and process-local dict become a single dedicated vector database (pgvector for small/medium, Qdrant or Pinecone for large). Each row carries a `tenant_id` and `doc_id`; queries filter on both. The `VectorStore` interface in this repo is small (`add`, `search`, `size`) precisely so this swap is a one-file change.

**Async, batched, and offloaded work.** Embedding and FAISS search move off the request thread (`asyncio.to_thread`). Ingestion of large documents becomes a background job — the API returns a `job_id`, a worker picks up the document, chunks/embeds in batches, and writes to the store. Status is polled via `GET /ingest/{job_id}`.

**Better retrieval.** Hybrid search (BM25 + dense, fused with reciprocal-rank fusion) handles keyword-heavy questions that pure embeddings miss. A cross-encoder reranker (e.g. `bge-reranker-base`) on the top-50 → top-5 step roughly doubles answer faithfulness in practice. MMR or a small diversity penalty avoids returning five near-duplicate chunks. Per-document metadata filters let callers scope a query.

**Streaming answers.** `/ask` upgrades to SSE; the Anthropic SDK already streams tokens. Cuts time-to-first-token from ~1s to ~150ms for a typical answer.

**Caching.** Embed-once-per-question caches the question vector (key: hash of question + embedding model). For repeated questions on a stable corpus the full pipeline cost drops to a FAISS search and a cache hit.

**Observability.** Per-stage timings (chunk count, embedding latency, retrieval latency, LLM tokens, total) emitted as structured logs and as Prometheus histograms. A correlation id flows from the route through every log line. Sampled traces capture the chunks retrieved for each answer so retrieval-quality regressions can be debugged after the fact.

**Production hardening.** Authentication (signed bearer tokens or OAuth), per-tenant rate limits, request-size caps for uploads, a virus-scan step for incoming files, and stricter input validation on the question payload. A small admin endpoint to evict a `doc_id` from the store.

**Evaluation harness.** A held-out set of `(document, question, expected_answer)` tuples, runnable as `pytest -m eval`, with both retrieval metrics (recall@k, MRR) and answer metrics (LLM-as-judge faithfulness). Without this it's impossible to tell whether changing a chunking parameter or a reranker helps or hurts.

**Schema evolution for the LLM contract.** The system prompt and the user-prompt format live in a single place (`app/rag/llm.py`). Versioning them — and storing the version with every answer — lets a future change be A/B tested rather than swapped in blind.

## 7. Testing strategy

* **Unit tests** for the chunker and the vector store cover the pure-Python behaviour: boundary cases, dimensions, overlap, top-k capping. No external dependencies, run in milliseconds.
* **End-to-end API tests** use FastAPI's `TestClient` to exercise the full pipeline with the mock LLM. They confirm wiring is correct: a `/ingest/text` call followed by `/ask` returns a retrieved chunk whose content matches the question.
* The mock LLM makes E2E tests deterministic — no model rolls, no flakiness.

The harness deliberately doesn't mock the embedder. Loading a real sentence-transformer once per test session catches bugs that pure-mock tests miss (dimension mismatches, normalisation issues, tokenizer surprises) without slowing the suite enough to matter.
