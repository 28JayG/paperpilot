# PaperPilot

A mini literature-review assistant. Upload research papers (PDF), ask questions across all of
them, and get streamed answers with **inline citations to the exact paper and page** — with a
side panel that shows the quoted source for every citation.

It runs **fully local and free by default**: local embeddings and a local LLM (Ollama), swappable
to the Claude API with a single environment variable.

![Chat answering a question with an inline citation and a Sources panel](docs/screenshots/chat-cited-answer.jpg)
![Library page with an uploaded, processed paper](docs/screenshots/library-ready.jpg)

## What it does

- **Ingest** — upload a PDF; it extracts text per page (pypdf), splits it into overlapping
  token windows (keeping each chunk's page range), embeds each chunk, and stores it in Postgres
  with pgvector. Processing runs in the background with live status in the UI.
- **Ask** — hybrid retrieval over all papers: dense **vector search** (pgvector / HNSW) plus
  Postgres **full-text search**, merged with **Reciprocal Rank Fusion**. The top chunks are sent
  to an LLM, whose answer is streamed back token-by-token over **Server-Sent Events** with
  `[1]`, `[2]` citations. If the retrieved chunks don't support an answer, it says so instead of
  guessing.
- **Summarize** — a structured mini-review of a topic across the papers (themes, key findings,
  disagreements), with the same citations.
- **Cite** — only the sources the answer actually cited are listed, each with paper, page range
  and a quoted snippet; clicking a citation opens its source.

## Stack

**Backend** — Python 3.12 · FastAPI · SQLAlchemy 2 + Alembic · Postgres 16 + pgvector (HNSW) ·
sentence-transformers (`BAAI/bge-small-en-v1.5`) · an LLM provider interface (Ollama locally, or
Anthropic/Claude) · uv · pytest · ruff · mypy (strict).

**Frontend** — Next.js (App Router) · TypeScript · Tailwind CSS. Library page (upload, status),
streaming chat, clickable citations with a source side panel; accessible (ARIA live log,
labelled controls, keyboard navigation, focus states).

**Infra** — docker-compose (Postgres today; API/web images land with the deploy work).

## Run it locally

Prerequisites: Docker, [uv](https://docs.astral.sh/uv/), Python 3.12, Node 20+, and
[Ollama](https://ollama.com) for the default local LLM.

**1. Database**

```bash
cp .env.example .env            # local-dev defaults; never commit a real .env
docker compose up -d db         # Postgres + pgvector on localhost:5433
```

**2. Local LLM (free, offline)**

```bash
ollama pull llama3.2            # ~2 GB; `ollama serve` runs automatically on most installs
```

To use Claude instead, set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in `.env`.

**3. API**

```bash
cd backend
uv sync                         # create .venv from uv.lock
uv run alembic upgrade head     # create tables and indexes
uv run uvicorn app.main:app --reload   # http://localhost:8000  (docs at /docs)
```

The first start downloads the embedding model (~130 MB) into the Hugging Face cache.

**4. Web app**

```bash
cd web
npm install
npm run dev                     # http://localhost:3000
```

The default API URL is `http://localhost:8000` (override with `NEXT_PUBLIC_API_URL`). The API's
CORS default already allows `http://localhost:3000`.

## Tests

```bash
cd backend
uv run pytest                   # unit tests
uv run pytest -m integration    # needs `docker compose up -d db`; uses a separate *_test DB
uv run pytest -m model          # loads the real embedding model (slow)
uv run ruff check . && uv run mypy app
```

~150 test cases cover chunking, cosine similarity, RRF, vector and full-text search, hybrid
retrieval, the prompt builder, citation parsing, the LLM providers, and the API endpoints.

### End-to-end (Playwright)

One browser test drives the whole stack — upload a PDF, wait for it to process, ask a question,
and assert the streamed answer cites a clickable source. It boots the API and web servers itself,
using the deterministic `stub` LLM provider (`LLM_PROVIDER=stub`) so the run needs neither Ollama
nor an API key:

```bash
docker compose up -d db          # Postgres must be running
cd web
npx playwright install chromium  # once
npm run test:e2e
```

## Evaluation

Retrieval quality is measured against a small fixed corpus with a known answer for each question,
so changes to chunking or search can be judged by a number rather than a guess:

```bash
cd backend
uv run python -m eval.run            # ingests the corpus into an isolated *_eval DB, then scores
uv run python -m eval.run --top-k 1  # stricter: only the single top chunk counts
```

It reports **hit rate** (how often the correct paper appears in the top-k results) and **mean
reciprocal rank** (how high the correct paper ranks). On the built-in corpus it currently scores
90% hit rate at top-1 and 100% at top-3 (MRR 0.95).

## Status

Backend and frontend are feature-complete and verified end to end (upload → ask → cited,
streamed answer). Unit and integration tests and the web build run in GitHub Actions CI; a
Playwright end-to-end test runs locally. Still to come: an architecture diagram and deploy notes.

## Learning notes

This was built as a learning project; [LEARNING.md](LEARNING.md) records the concepts,
trade-offs, and design decisions phase by phase.

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for setup and the checks CI
runs (the same ones you can run locally).

## License

[MIT](LICENSE) © Jay Gandhi
