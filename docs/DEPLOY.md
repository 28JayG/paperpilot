# Deployment notes

PaperPilot has three deployable parts:

| Part | Where | Notes |
|---|---|---|
| Web (Next.js) | **Vercel** | Static + server components; needs the API's public URL |
| API (FastAPI) | **Render** or **Fly.io** | Runs migrations on deploy; serves SSE |
| Database (Postgres + pgvector) | Managed Postgres | Must support the `vector` extension |

These are notes, not a one-click pipeline — the project hasn't been deployed yet, so treat the
exact dashboard steps as a starting point and check each provider's current docs.

## 1. Database first

The API needs a Postgres that can run `CREATE EXTENSION vector` (the first migration does this and
builds an HNSW index). Both of these work:

- **Render Postgres** — supports the `vector` extension.
- **Fly Postgres** — use a pgvector-enabled image (or `CREATE EXTENSION vector` on a cluster whose
  image bundles it).

Copy the connection string it gives you and convert it to the driver this app uses — SQLAlchemy
needs the `postgresql+psycopg://` scheme, and managed URLs usually require TLS:

```
postgresql+psycopg://USER:PASSWORD@HOST:5432/DBNAME?sslmode=require
```

## 2. API — Render or Fly

**Environment variables**

| Variable | Value |
|---|---|
| `DATABASE_URL` | the `postgresql+psycopg://…` URL from step 1 |
| `CORS_ORIGINS` | `["https://your-app.vercel.app"]` (the web origin, as JSON) |
| `LLM_PROVIDER` | `anthropic` for a hosted demo, or `stub` for a zero-cost deterministic one |
| `ANTHROPIC_API_KEY` | required when `LLM_PROVIDER=anthropic` |

**Start command**

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

**Run migrations on each deploy** with a release / pre-deploy command so the schema is current
before traffic arrives:

```bash
uv run alembic upgrade head
```

- **Render** — a Web Service with root directory `backend`. Set the start command above, add the
  env vars, and set the Pre-Deploy Command to the migration. Render injects `$PORT`.
- **Fly.io** — `fly launch` from `backend/`, set secrets with `fly secrets set …`, and add a
  `[deploy] release_command = "uv run alembic upgrade head"` to `fly.toml`. Fly provides `$PORT`
  (default 8080) — bind to it.

**The embedding model.** On first use the API downloads `bge-small-en-v1.5` (~130 MB) into the
Hugging Face cache, which makes the first request after a cold start slow. For a snappier service,
pre-download it during the image build (run a one-line script that constructs the embedder) so the
weights ship inside the image.

**The LLM in production.** The local default (Ollama) needs a host that runs the model — heavy for
a small deploy. For a public demo, prefer `LLM_PROVIDER=anthropic` with a key, or
`LLM_PROVIDER=stub` for a free, deterministic demo (canned answers, real retrieval and citations).

## 3. Web — Vercel

- Import the repo and set the **root directory to `web`** (Vercel detects Next.js and the build
  command automatically).
- Set one environment variable: `NEXT_PUBLIC_API_URL` = the API's public URL (e.g.
  `https://paperpilot-api.onrender.com`). It's read at build time, so redeploy after changing it.
- After the first deploy, copy the Vercel domain back into the API's `CORS_ORIGINS` and redeploy
  the API, or the browser will block the cross-origin calls.

## Checklist

1. Database up, `vector` extension available.
2. API deployed, env vars set, `alembic upgrade head` run, `/health` returns 200.
3. Web deployed with `NEXT_PUBLIC_API_URL` pointing at the API.
4. API `CORS_ORIGINS` includes the Vercel domain.
5. Upload a PDF, wait for **Ready**, ask a question, confirm a cited streamed answer.
