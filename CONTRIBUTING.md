# Contributing to PaperPilot

Thanks for your interest! PaperPilot is a learning-oriented portfolio project, so clarity is
valued as much as correctness. This guide covers local setup and the checks CI runs.

## Setup

See the [README](README.md#run-it-locally) for the full local setup (Postgres, API, web, and the
local LLM). In short:

```bash
docker compose up -d db          # Postgres + pgvector
cd backend && uv sync            # Python deps
uv run alembic upgrade head      # schema
```

## Before you open a pull request

The same checks run in CI, so run them locally first.

**Backend** (`cd backend`):

```bash
uv run ruff check . && uv run ruff format --check .   # lint + formatting
uv run mypy app eval                                   # types (strict)
uv run pytest -m "not model"                           # unit + integration (needs the db container)
```

**Frontend** (`cd web`):

```bash
npm run lint
npx tsc --noEmit
npm run build
```

The Playwright end-to-end test (`npm run test:e2e`) needs Postgres up (`docker compose up -d db`)
and the browser installed once (`npx playwright install chromium`). It boots the stack with the
`stub` LLM provider, so no Ollama or API key is required. Run it before changing the upload or
chat flow.

## Conventions

- **Typed throughout.** Python passes `mypy --strict`; the frontend passes `tsc`. No `any` or
  `# type: ignore` without a reason in a comment.
- **Small, focused commits** with clear messages (we use Conventional Commit prefixes such as
  `feat:`, `fix:`, `docs:`, `test:`).
- **Tests for behaviour changes.** Backend logic is covered by `pytest`; add or update tests
  alongside the change.
- **No secrets in the repo.** Configuration comes from environment variables; see `.env.example`.

## Project layout

- `backend/` — FastAPI app (`app/`), tests (`tests/`), retrieval evaluation (`eval/`).
- `web/` — Next.js (App Router) frontend.
- `LEARNING.md` — notes on the concepts and trade-offs behind each phase.
