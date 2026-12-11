# PaperPilot

A mini literature-review assistant: upload research papers (PDF), ask questions across them, and get
answers with inline citations to the exact paper and page.

> Status: **Phase 1** (ingestion pipeline). Retrieval, answers, the UI and evaluation come in later phases.
> Architecture, design trade-offs and deploy notes arrive with Phase 4; see [LEARNING.md](LEARNING.md) meanwhile.

## Stack

FastAPI · SQLAlchemy 2 + Alembic · Postgres 16 + pgvector · sentence-transformers (`BAAI/bge-small-en-v1.5`) · uv · pytest

## Run it locally

Prerequisites: Docker, [uv](https://docs.astral.sh/uv/), Python 3.12.

```bash
cp .env.example .env            # local-dev defaults; never commit .env
docker compose up -d db         # Postgres + pgvector on localhost:5433

cd backend
uv sync                         # create .venv from uv.lock
uv run alembic upgrade head     # create tables and indexes
uv run uvicorn app.main:app --reload
```

Open http://localhost:8000/docs and try `POST /papers` with a PDF, then poll `GET /papers/{id}`.
The first start downloads the embedding model (~130 MB) into the Hugging Face cache.

Or run everything in containers: `docker compose up --build` (the API migrates on start).

## Tests

```bash
cd backend
uv run pytest                       # fast unit tests
uv run pytest -m integration        # needs `docker compose up -d db`; uses a separate paperpilot_test DB
uv run pytest -m model              # loads the real embedding model
uv run ruff check . && uv run mypy app
```
