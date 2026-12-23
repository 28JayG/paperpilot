# LEARNING.md

A running log of what PaperPilot taught me: concepts, the trade-offs we chose, and my mistakes.

---

## Phase 1: Ingestion pipeline

### Concepts (with the JS/TS mental model)

| Python / RAG concept | Closest thing in my JS/TS world | Notes |
|---|---|---|
| `pyproject.toml` + `uv.lock` | `package.json` + `pnpm-lock.yaml` | `uv run x` ≈ `pnpm exec x`; `.venv` is a per-project interpreter + deps |
| ruff / mypy `--strict` | eslint+prettier / `tsc --noEmit` with `strict` | mypy only checks; types are erased at runtime, as in TS |
| pydantic models | zod schemas | but they *are* the classes, so no `z.infer` step |
| pydantic-settings | a zod-validated `env.ts` (t3-env) | fails at startup, not on first use |
| FastAPI route + type hints | Next.js route handler + zod parse | the signature *is* the validation and the OpenAPI doc (`/docs`) |
| `Depends(...)` | tRPC `ctx` / per-request DI | override in tests with `app.dependency_overrides` ≈ `vi.mock` |
| SQLAlchemy 2 ORM (`Mapped[...]`) | Drizzle schema-in-code | `Session` = unit of work: tracks changes, flushes on `commit()` |
| Alembic | `prisma migrate` / `drizzle-kit` | migrations are Python with `upgrade()`/`downgrade()` |
| `typing.Protocol` | a TS `interface` (structural) | classes never say `implements` |
| `BackgroundTasks` | Next.js `after()` / Vercel `waitUntil` | runs after the response, same process, not durable |
| `lifespan` | module-level setup / `instrumentation.ts` | load the model once, not per request |

**Embeddings.** An embedding model maps text to a fixed-length vector (384 floats for bge-small).
Texts with similar meaning land close together, and "close" is measured by the *angle* between vectors:
cosine similarity. We L2-normalize every vector, so cosine similarity equals the dot product, and
pgvector's `<=>` operator returns cosine *distance* = `1 - similarity`.

**Asymmetric retrieval.** BGE was trained with queries prefixed by *"Represent this sentence for
searching relevant passages: "* and passages left bare. A question and the passage answering it look
different, and the prefix tells the model which side it's encoding.

**Chunking.** We embed chunks, not whole papers. One vector per paper blurs every topic together, and
the model only reads 512 tokens anyway. Overlap keeps a sentence that straddles a boundary intact in
at least one chunk. Chunks are measured in *the model's* tokens (WordPiece), not words. "pgvector"
is several tokens.

**HNSW index.** HNSW is a layered "small-world" graph you greedily walk towards the query vector. It's
approximate: very fast, with recall slightly below 100%. `m` (edges per node) and `ef_construction` (build-time
search width) trade build time and memory for recall. `vector_cosine_ops` must match the operator we
query with (`<=>`), or Postgres silently skips the index.

**Full-text search column.** `tsv` is a `GENERATED ALWAYS ... STORED` `tsvector` (stemmed lexemes,
stop words removed), with a GIN index. Postgres keeps it in sync, so no app code can forget to. Phase 2
combines it with vector search.

### Trade-offs we chose

- **Chunk size 480 tokens, not the ~800 in the brief.** bge-small reads at most 512 tokens (510 plus
  `[CLS]`/`[SEP]`). An 800-token chunk would have its last ~300 tokens silently ignored when
  embedded, though they'd still be shown to the LLM. Retrieval would miss text the answer later cites.
  `build_embedder` refuses a config that would truncate. To get 800-token chunks, swap in a
  long-context model (e.g. `bge-m3`, 8k tokens, 1024-dim), which also needs a migration for the vector size.
- **Chunks may span pages**, so we store `page_start`/`page_end` instead of a single page. Per-page
  chunking is simpler but cuts paragraphs at page breaks and leaves tiny tail chunks.
- **Sync SQLAlchemy + plain `def` endpoints.** FastAPI runs them in a threadpool. This is simpler than
  async SQLAlchemy (no lazy-loading traps) and fine at this scale. Phase 2 streams with async where it matters.
- **BackgroundTasks instead of a job queue.** It needs zero infrastructure, but work is lost if the
  process dies. Mitigation: on startup, mark `pending`/`processing` papers as failed. The next step
  would be a queue (arq/Celery ≈ BullMQ) plus storing the PDF in object storage for retries.
- **PDF bytes aren't stored.** That keeps the deploy free of a persistent disk. The cost is that
  re-processing needs a re-upload.
- **Dedupe by SHA-256** of the bytes: a unique constraint, with a 409 on conflict. Retrying is allowed if
  the earlier attempt failed.
- **Embedding dim is fixed in the schema** (`vector(384)`). Swapping models is a migration plus a
  re-embed, and `papers.embedding_model` records which model produced each paper's vectors.
- **Validate by magic bytes (`%PDF-`)**, not the client's `Content-Type`, which the client controls.

### My implementations (reviewed)

- [x] `chunk_pages` in `backend/app/ingest/chunker.py`. Spec: `backend/tests/test_chunker.py`
- [x] `cosine_similarity` in `backend/app/embeddings/similarity.py`. Spec: `backend/tests/test_similarity.py`

### Mistakes I made

- **cosine_similarity (TS draft): no zero-vector check.** `[0, 0]` vs `[1, 1]` returned `0 / 0 = NaN` instead of throwing. NaN does not crash anything: it spreads into every later calculation and sorts unpredictably, so a bug shows up far from its cause. Rule: when dividing, ask "can the bottom be 0?" and decide on purpose.
- **cosine_similarity (Python): JavaScript habits.** `if(...)` parentheses, `camelCase` names and single quotes all work, but they aren't Python style: write `if cond:`, `snake_case` and double quotes. `ruff format` fixes the formatting automatically. Imports go standard library first, sorted (`import math` before `from collections.abc ...`); `ruff check --fix` handles that.
- **Deleted the docstring** while replacing the stub. A docstring is Python's JSDoc, and it was the function's contract (what it raises and when). Replace only the body.
- **window_starts (TS draft 1): stop condition checked the window's start, not its end.** `while (start < tokenCount - 1)` dropped the last token for `(5, 4, 0)`, gave a one-token document no chunks at all, and added a redundant tail window for `(20, 5, 2)`. 4 of 6 cases passed by coincidence. Fix: push first, then stop if `start + maxTokens >= tokenCount`, i.e. "does this window reach the last token?" Lesson: lost text is the worse failure. It is never embedded, so search can't find it, and nothing reports an error.
- **camelCase again** (`cutIndex` in `window_starts`). Second time; ruff doesn't enable the naming rule, so this one has to be a habit.
- **joinPages (TS, 3 drafts; final version given after the third).** (1) Used the array index (`i + 1`) as the page number instead of `page.number`; tests passed only because the pages happened to be numbered 1..n. (2) Added the separator *after* a page unless it was last in the input, so a blank last page left a trailing `\n\n`; you can't know the future, so decide from the past ("have I already kept a page?"). (3) Pushed to `pageStarts` and *then* checked `pageStarts.length > 0`, which is always true; then recorded the offset before appending separator+text as one string, so offsets pointed at the separator. Lesson: when a value depends on state you're changing, the order of statements is the logic. Run the cases instead of tracing by hand.
- **join_pages (Python): used `"""..."""` strings as comments inside the loop.** Python comments are `#`. A triple-quoted string is only a docstring as the *first* statement of a module, class or function; anywhere else it's a string expression that gets evaluated and thrown away, and no tool reads it as documentation. Also: an empty list is falsy, so `if page_starts:` is the idiomatic `if len(page_starts) > 0:`.
- **pageAt (TS draft 1): binary search found the wrong neighbour.** It returned the first page start `>=` the offset (the *next* boundary) instead of the last one `<=` it (the boundary already passed). Exact hits and offsets past the last start passed; every offset *between* two starts returned the following page. Fixed in draft 2 by remembering the last `<=` match while searching. Lesson: binary search is a classic home for off-by-one bugs; in Python use the standard library's `bisect` instead of hand-rolling it.
- **camelCase a third time** (`atIndex` in `page_at`). Worth a deliberate check before every paste.
- **Python negative indexes (learned in page_at).** `items[-1]` is the *last* item, not an error. If `bisect_right(...) - 1` ever came out as `-1` (an offset before the first page start, or an empty list), `page_starts[-1]` would silently return the *last* page instead of failing. JS would give `undefined`; Python gives a wrong answer that looks right. That's why the docstring pins down the precondition (non-empty, first offset is 0).
- **chunk_pages (4 drafts).** (1) `text[a, b]` instead of `text[a:b]`: a comma makes a tuple, a colon makes a slice. (2) Treated `window_start + max_tokens` as the last token's index; it is the first token *after* the window (exclusive end), and the last window is usually shorter, so it ran off the end of the list. (3) `tokens[start:max_tokens]` used the length as the slice's end position; the end is `start + length`. It only worked for window 0 because start was 0. (4) `.pop()` returns *and removes* the last item: it handed back a tuple where an index was expected, and silently made `token_count` one too small. Read the last item with `[-1]`; don't mutate what you still need. Lesson: I handed over instructions before the problem was clear, and you couldn't write the logic. What unlocked it was tracing one window by hand ("the cat sat on the mat") and only then writing code. Do that first, every time.
- **reciprocalRankFusion (TS, 2 drafts).** Draft 1: hard-coded exactly two lists (`rankings[0]`, `rankings[1]`) and threw on fewer, so zero or one list failed; used `indexOf` (0-based) where the formula needs a 1-based position, so every score was a notch too high; sorted by id (`a[0] - b[0]`) instead of by score descending (`b[1] - a[1]`). Only 1 of 9 cases passed, by accident. Draft 2 loops over any number of lists and accumulates points in a `Map`: 9/9. Lesson: don't hard-code a count that should be "any number"; and when your by-hand answer disagrees with the code, the code is wrong in a specific place, so trace one id through it.
- **reciprocal_rank_fusion (Python).** Passed all 9 tests first run. Two things to carry forward: the docstring got deleted again (it is the contract; replace only the `raise NotImplementedError` line), and the error said "greater than 0" while the code allows `k = 0`, so message and condition disagreed. Say what the check actually enforces ("must not be negative").
- **Not understanding the problem.** The key idea was that `tokenize` returns *positions* (spans) into the text, not the tokens themselves, so there are two coordinate systems (token numbers and character positions) and `spans` is the bridge between them.

### Step 5b: swapping in a local LLM (Ollama)

- **Why this was a small change.** The LLM already sat behind the `LLMProvider` interface (a `Protocol`, like a TS `interface`). Adding `OllamaProvider` next to `AnthropicProvider` and a `LLM_PROVIDER` env switch meant nothing in retrieval, the prompt or the API had to change. This is the concrete payoff of coding to an interface rather than calling the SDK directly from the pipeline.
- **Ollama.** A small server that runs a model locally and speaks HTTP (`POST /api/chat`), free and offline. In JS terms it's like a local API route you POST to. Install from ollama.com, then `ollama pull llama3.2` and `ollama serve`.
- **NDJSON streaming.** Ollama streams newline-delimited JSON: one JSON object per line, the last with `"done": true`. We read it with httpx's `iter_lines()` and `json.loads` each line, like reading a `ReadableStream` line by line. (Anthropic's SDK hides this behind `text_stream`; here we parse the wire format ourselves.)
- **Testing without a server.** `httpx.MockTransport` lets tests return canned NDJSON (and simulate a refused connection or a 404) with no network and no model, the same trick as injecting a fake client into `AnthropicProvider`.
- **Defaults changed.** `LLM_PROVIDER` defaults to `ollama` and `LLM_MAX_TOKENS` dropped to 1024, so the whole app (local embeddings + local LLM) runs free out of the box. Switch to Claude later with `LLM_PROVIDER=anthropic` + a key.

- **cited_source_numbers (Python, step 6).** Passed all 11 tests first try. Good use of `dict.fromkeys(...)` for order-preserving dedupe and the chained comparison `0 < x <= source_count`. Concept: citations `[n]` link a claim to source n; we number the chunks in the prompt, the model writes `[n]`, and this parser reads them back so the UI lists only the sources actually cited, in order, once each, dropping any number the model invented. By the time it runs the AI work is done: it is plain text processing over a finished string.

### Step 6: the /ask endpoint (Server-Sent Events)

- **SSE (Server-Sent Events).** A one-way text stream over one long-lived HTTP response: the server writes small `event:`/`data:` messages as they're ready. Like returning a `ReadableStream` from a Next.js route and writing chunks; simpler than WebSockets because data only flows server->browser. We send three event types: `token` (answer pieces), `sources` (the cited list, once at the end), and `done`/`error`.
- **FastAPI `StreamingResponse`** with `media_type="text/event-stream"` and a plain generator. Headers `Cache-Control: no-cache` and `X-Accel-Buffering: no` stop proxies from buffering the stream.
- **DB session lifetime.** `retrieve()` runs inside the route handler while the request's session is open; the streaming generator afterwards touches no database (it works from `RetrievedChunk` dataclasses, not live ORM rows). Doing retrieval inside the generator would risk using a closed session.
- **Collect-while-streaming.** Each token is both sent to the browser and appended to a buffer; once the stream ends, `"".join(pieces)` is the full answer, which the citation parser reads. Citations can't be parsed mid-stream because `[1]` may arrive split across pieces.
- **Empty library short-circuit.** No chunks -> send the fixed NO_ANSWER text and never call the LLM (no cost), proven by a test asserting `llm.calls == []`.
- **Wiring new dependencies.** The LLM provider is built once in the lifespan and shared via `LLMProviderDep`, exactly like the embedder; `create_app` gained an `llm_factory` so tests inject a `FakeLLM`.
- **Testing a stream.** `TestClient` collects the whole SSE body into `res.text`; a small parser splits it back into `(event, data)` pairs. `FakeLLM` yields canned pieces and records calls, so no model or network is needed.

### Step 7: the /summarize endpoint

- **Almost entirely reuse.** The literature-review feature needed only a second system prompt (`SUMMARY_SYSTEM_PROMPT`, asking for Themes / Key findings / Disagreements) and a thin endpoint. Retrieval, the provider, SSE streaming, the cited-sources logic and the citation parser were all shared, unchanged.
- **Refactor to share, not copy.** Pulled the numbered `<sources>` block out of `build_prompt` into `render_sources`, used by both prompts, and pulled the SSE streaming out of the `/ask` handler into `_events` / `_stream`, used by both endpoints. `prompt is None` now signals the empty-library short-circuit for either route. A feature that mostly reuses existing code is a sign the earlier layering (interface for the LLM, pure functions for citations, retrieval returning plain dataclasses) was right.

### Phase 2 quiz

1. **Hybrid search** (correct). Vector search = meaning (misses exact terms like `BERT-large`); text search = exact words (misses synonyms). Each covers the other's blind spot.
2. **RRF** (correct, one term fixed). Scores live on different scales (kg vs inch), so adding them is meaningless; RRF uses rank positions, and agreement across both lists is a strong signal. **Correction: the lists are chunk *ids*, not tokens** — ids ranked by closeness (vector) / relevance (text). Keep "token" for chunking, "chunk id" for retrieval.
3. **Query vs embedding** (retry passed). Vector search compares vectors, and the DB can only measure distance between vectors, so the question must be embedded with the same model; raw text has no coordinates. Text search is the opposite (needs words).
4. **SSE + buffer** (retry passed). SSE = one-way stream, open response, real-time render. Buffer because a `[n]` citation can split across two streamed pieces, so citations are parsed once the full answer is assembled (also needed to build the final source list).
5. **"Don't guess"** (correct). The no-answer rule lives in the system prompt (the "A") and the LLM follows it; `retrieve()` stays a pure ranking mechanism. Separation of concerns.

### Phase 3: the Next.js frontend

- **The SSE client can't be EventSource.** The browser's built-in `EventSource` only does GET, but `/ask` and `/summarize` are POST (the question/topic is in the body). So `lib/stream.ts` uses `fetch`, reads `response.body` as a `ReadableStream`, and parses the SSE frames by hand: accumulate decoded text in a buffer, split on the blank line (`\n\n`) between events, and read each event's `event:` and `data:` lines. Partial events stay in the buffer until the next chunk completes them — the mirror of the backend's "collect while streaming".
- **Server vs client components.** The page shells (`page.tsx`, `layout.tsx`) are server components; the interactive parts (upload, status polling, the streaming chat) are `"use client"` islands. Data fetching lives in the client because it's inherently interactive (polling, streaming, user events).
- **Status polling.** After an upload the paper is `pending`/`processing`; the library polls `GET /papers` every 2s and stops once nothing is busy — a plain `setInterval` gated on `isBusy(papers)`, no websockets needed.
- **Accessibility.** The transcript is `role="log"` with `aria-live="polite"` so a screen reader announces streamed answers; citations are real `<button>`s with `aria-label`; the composer has a labelled textarea and Enter/Shift+Enter handling; a skip-to-content link and visible focus rings throughout.
- **Why no EventSource reconnect logic.** EventSource auto-reconnects; our fetch reader doesn't. For a one-shot answer stream that's correct — a dropped connection should surface as an error, not silently restart and replay tokens.

### Phase 4: evaluation (retrieval quality)

- **Why measure retrieval.** The generation step can only be as good as the chunks it is given, so the honest question for a RAG system is "does search surface the right source?" The eval answers that with a number instead of a vibe, so a change to chunking, the embedding model, or the fusion can be judged objectively.
- **Hit rate (recall@k).** For each question we know which paper should answer it. A retrieval is a "hit" if a chunk from that paper appears in the top-k results. Hit rate = hits / questions. It cares only about *whether* the right source was found, not where it ranked.
- **MRR (mean reciprocal rank).** The average of 1/rank of the first correct result (0 if missed). It rewards ranking the right source *higher*: rank 1 scores 1.0, rank 2 scores 0.5. Hit rate and MRR together tell you both "did we find it" and "how near the top".
- **Pick k to match reality.** With only 3 short papers (~6 chunks total), top_k=6 returns almost the whole corpus, so it scores 100% trivially — a meaningless number. recall@1 (90%) is the discriminating measure here. Always report the eval at a k the retriever actually has to choose within.
- **Isolation.** The eval ingests into a dedicated `*_eval` database (created fresh and migrated each run, like the test DB), so the dev library's papers can't pollute the results, and runs are reproducible.
- **Design:** `RetrievedChunk` carries `paper_id`, so hits are matched on paper id, not on the paper's title string — robust to how the title is derived from the PDF.

### Phase 4: end-to-end test (Playwright)

- **What an E2E proves that unit tests can't.** The unit and integration tests check pieces in isolation; the Playwright test drives the real browser against the real stack (upload a PDF -> wait for processing -> ask -> assert a cited, clickable source). It's the only test that exercises the SSE streaming, the citation rendering, and the API<->web wiring together.
- **A deterministic `stub` LLM provider.** The real answer comes from Ollama (slow, must be installed) or Claude (costs money), and both are non-deterministic - a bad basis for an assertion. So I added a third provider behind the same `LLMProvider` interface, selected with `LLM_PROVIDER=stub`, that streams a fixed answer citing `[1]`. This is the payoff of coding to an interface from day one (TS analogy: swapping a real `fetch` client for a canned one in a test).
- **Splitting `[1]` across streamed pieces** in the stub deliberately exercises the "collect the whole answer, then parse citations" path - the same reason the SSE endpoint buffers before finding citations.
- **Playwright starts the servers, not me.** `webServer` in the config boots the API and web dev server and waits for a health URL; `reuseExistingServer` lets a local run reuse ones already up. One gotcha cost a run: **`webServer` starts before `globalSetup`**, so creating the e2e database in `globalSetup` was too late - the API crashed on a missing DB. Fix: create + migrate the DB as part of the API's own `webServer` command (chained with `&&`, which the shell runs on Windows and POSIX alike).
- **Isolation again.** The E2E uses its own `paperpilot_e2e` database, dropped and recreated each run, so it never touches dev data - same pattern as the test and eval databases.
- **Not in CI (yet).** The E2E loads the real embedding model to process the upload, which CI skips to stay fast and network-free; it runs locally. Wiring it into CI would mean caching the model download.

### Quiz

1. **Embeddings and cosine similarity** (weak, needs a retry). An embedding turns text into a *vector* (384 numbers), not "chunks of tokens". Cosine similarity compares the *direction* of two vectors (the angle), not a distance between tokens, and it ignores length because direction carries the meaning. **Score 1 = same meaning, 0 = unrelated (right angle)**; I said 0 meant "the same".
2. **Why chunk** (mostly right). Right: one vector for a whole paper blurs every topic together. Missing: the model reads only ~512 tokens, so the rest of a long paper would be silently ignored; citations need page-level precision. The "computation cost" reason is weak: the total text embedded is the same either way.
3. **Overlap** (good). Right on the boundary-sentence purpose, the infinite loop at `overlap == max_tokens`, and skipped tokens when negative. Sharper: the infinite loop is loud (it hangs), the skipped tokens are silent (no error, text just never searchable).
4. **Inside chunk_pages** (partial). Right that `tokenize` returns `(start, end)` spans with an exclusive end. Missing: the two coordinate systems (token numbers vs character positions), with spans as the bridge between them; and why we slice the original text (it keeps the original spacing and newlines; joining subword tokens would not).
5. **Choosing the numbers** (good). 480 because the model reads 512 tokens (510 usable after two special tokens), so an 800-token chunk has its last ~300 tokens ignored when embedded but still shown to the LLM. To compare settings: measure retrieval hit rate on a fixed question set (Phase 4 eval), and remember that changing the size means re-chunking and re-embedding every stored paper.

**Retry (passed).** Q1: the model outputs a 384-number vector (a point on the map of meaning); cosine 1 = same direction/meaning, 0 = unrelated, -1 = opposite. Q4: a chunk's text is the original string sliced from the first token's start to the last token's end, which keeps spaces and line breaks.

### Phase 4 quiz

1. **Hit rate vs MRR** (strong). Right that hit rate = *did the right source appear in top-k* and MRR = *how high it ranked*. Fix: MRR isn't "qualitative" — it's still a number, just **rank-weighted** (rank 1 = 1.0, rank 2 = 0.5). Missed on the day: *why top_k=6 was meaningless* — with ~6 chunks total, top_k=6 returns the whole corpus so it can't miss; recall@1 (90%) is the honest number because the retriever has to actually choose. Rule: report the eval at a k where the system must discriminate.
2. **Why CI needs real Postgres** (the real miss — a misconception). I said "CI sets up the production environment". **CI is a test environment, not production.** It needs a real Postgres because the integration tests exercise actual pgvector (`<=>`, HNSW) and Postgres full-text (`tsvector`/`tsquery`) — none of which can be mocked, so a mock would test nothing. It's about *fidelity*. Separately, we exclude the `model`-marked test from CI because it downloads the ~130 MB embedding model (slow, network-bound); the rest use a `FakeEmbedder`. Note the asymmetry: we fake the embedder (cheap to fake) but use a real DB (impossible to fake meaningfully).
3. **The stub provider** (right conclusion, shore up the reasons). A real LLM is a bad basis for an automated test for two reasons: **non-determinism** (different wording each run → can't assert) and **dependency/cost/speed** (needs Ollama or a paid key). The stub returns a fixed answer so assertions are reliable. The design choice I didn't name: the endpoints depend on the **`LLMProvider` interface (a Protocol)**, so adding a third implementation was a one-file change — the payoff of coding to an interface.
4. **Playwright** (didn't know the tool; nailed the DB part). Playwright is an E2E tool that drives a *real browser* against the *whole running stack* (like Cypress; contrast Jest/RTL which test components in a fake DOM). Ordering gotcha: **`webServer` starts before `globalSetup`**, so creating the e2e DB in `globalSetup` was too late and the API crashed on a missing DB — fix was to create+migrate the DB inside the API's own `webServer` command (`&&`-chained). DB isolation (got it): a small, known fixture corpus + a disposable `paperpilot_e2e` DB = a deterministic, self-contained, repeatable test that never touches dev data.
5. **Architecture trade-offs** (benefits solid; practice naming the cost too). (a) Hybrid retrieval: full-text rescues exact/rare tokens vector search smears over — *cost:* two queries + a fusion constant to tune, more latency. (b) pgvector-in-Postgres: one DB, SQL + vectors + transactions together, no extra infra — *cost:* a dedicated vector DB scales further (billions of vectors), and HNSW builds are memory-heavy. (c) SSE via `fetch`/`ReadableStream` vs `EventSource` (both are SSE): `EventSource` can only GET with no custom headers/body, and `/ask` is a POST with a JSON payload — *cost:* `EventSource` gives reconnection + parsing for free, so with `fetch` we parse frames and handle disconnects ourselves. Shape to drill: **benefit *and* cost in the same breath.**
