# Document QA API

A small FastAPI service that lets you upload a document and ask questions about its contents. It implements a textbook RAG pipeline — chunk, embed, store, retrieve, generate — using local sentence-transformer embeddings, an in-memory FAISS index, and Anthropic's Claude as the answering LLM (with a deterministic mock fallback so the project runs end-to-end without any API key).

> **Reviewers:** the implementation lives on the `solution` branch of this repository — the `main` branch is left as the original task scaffold.

## Quick start

### Option A — local Python (recommended for development)

**Windows (PowerShell):**

```powershell
git clone https://github.com/Hassan7196/Engineering-Lead-Technical-Test.git
cd Engineering-Lead-Technical-Test
git checkout solution

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt

# Optional: copy the env template and add your Anthropic key.
# Without a key the service still works — it just uses the mock LLM.
copy .env.example .env

uvicorn app.main:app --reload
```

**macOS / Linux:**

```bash
git clone https://github.com/Hassan7196/Engineering-Lead-Technical-Test.git
cd Engineering-Lead-Technical-Test
git checkout solution

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env

uvicorn app.main:app --reload
```

The first launch downloads the `all-MiniLM-L6-v2` embedding model (~80 MB) and caches it locally.

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive OpenAPI explorer.

### Option B — Docker

```bash
docker build -t doc-qa-api .
docker run --rm -p 8000:8000 \
  -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY \
  doc-qa-api
```

Or with compose:

```bash
docker compose up --build
```

### Running the tests

```bash
pip install -r requirements.txt
pytest
```

Tests use the mock LLM and a small real embedding model — no API keys required.

## API

| Method | Path           | Purpose                                        |
| ------ | -------------- | ---------------------------------------------- |
| POST   | `/ingest`      | Upload a `.txt` / `.md` / `.pdf` / `.docx` file |
| POST   | `/ingest/text` | Ingest raw text via JSON                        |
| POST   | `/ask`         | Ask a question against ingested documents       |
| GET    | `/health`      | Liveness + state snapshot                       |

### Examples

Ingest a file:

```bash
curl -F "file=@./policy.pdf" http://localhost:8000/ingest
```

Ingest raw text:

```bash
curl -X POST http://localhost:8000/ingest/text \
  -H 'Content-Type: application/json' \
  -d '{"text": "Refunds are allowed within 30 days of purchase.", "doc_id": "policy"}'
```

Ask a question:

```bash
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "What does the document say about refunds?"}'
```

Response:

```json
{
  "answer": "The document states that refunds are allowed within 30 days of purchase.",
  "sources": [
    {
      "doc_id": "policy",
      "chunk_index": 0,
      "score": 0.84,
      "text": "Refunds are allowed within 30 days of purchase."
    }
  ]
}
```

## Project layout

```
app/
  api/              FastAPI routes + dependency wiring
  models/           Pydantic request/response schemas
  rag/              The RAG pipeline (chunker, embedder, vector store, LLM, orchestrator)
  services/         Non-RAG support code (document loader for txt/pdf/docx)
  utils/            Small shared helpers (logger)
  config.py         Typed env-driven settings
  main.py           FastAPI app + lifespan
tests/              Unit + end-to-end tests
Dockerfile
docker-compose.yml
requirements.txt
.env.example
ARCHITECTURE.md     System design notes + scaling discussion
```

## Configuration

All settings come from environment variables (or a `.env` file). See [`.env.example`](.env.example) for the full list. The most relevant ones:

| Variable             | Default                                              | Notes                                           |
| -------------------- | ---------------------------------------------------- | ----------------------------------------------- |
| `ANTHROPIC_API_KEY`  | _(unset)_                                            | When unset, the mock LLM is used.               |
| `ANTHROPIC_MODEL`    | `claude-haiku-4-5-20251001`                          | Any Claude model identifier.                    |
| `EMBEDDING_MODEL`    | `sentence-transformers/all-MiniLM-L6-v2`             | Any sentence-transformers model.                |
| `CHUNK_SIZE`         | `800`                                                | Target characters per chunk.                    |
| `CHUNK_OVERLAP`      | `120`                                                | Characters of overlap between adjacent chunks.  |
| `TOP_K`              | `5`                                                  | Default retrieval depth for `/ask`.             |

## Design decisions (short version)

The longer version lives in [ARCHITECTURE.md](ARCHITECTURE.md).

* **FastAPI** — async, typed, generates OpenAPI docs for free, idiomatic for AI services.
* **sentence-transformers (`all-MiniLM-L6-v2`)** — local, CPU-friendly, no API key required for the embedding step, 384-dim vectors that work well with cosine similarity.
* **FAISS `IndexFlatIP`** — exact inner-product search. Embeddings are L2-normalised, so inner product equals cosine similarity. Switching to an approximate index (HNSW, IVF) is a one-line change when scale demands it.
* **Anthropic with mock fallback** — demonstrates a real LLM integration while letting reviewers run the service end-to-end with no paid account. The mock surfaces the top retrieved chunk so retrieval quality is visible without an LLM.
* **In-memory store** — fits the assignment's "do not overengineer" guidance. The `VectorStore` interface is small enough that persisting it (or swapping in pgvector, Qdrant, Pinecone) doesn't touch any other module.

## Known limitations

* The vector store is process-local and non-persistent. Restarting the server drops all ingested documents.
* PDF support relies on the embedded text layer; scanned PDFs need OCR which isn't included.
* No authentication, rate limiting, or per-user document isolation — out of scope for this exercise; covered in `ARCHITECTURE.md`.