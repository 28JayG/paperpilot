"""Streaming answer endpoints: POST /ask (a question) and POST /summarize (a topic).

Both retrieve hybrid chunks, build a prompt and stream the LLM answer to the browser over
Server-Sent Events: `token` events as the text is generated, then one `sources` event listing
only the cited sources, then a `done` event (or an `error` event if the provider fails).
"""

import json
from collections.abc import Iterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.answer.citations import used_sources
from app.answer.prompt import NO_ANSWER, Prompt, build_prompt, build_summary_prompt
from app.api.deps import EmbedderDep, LLMProviderDep, SessionDep, SettingsDep
from app.llm import LLMError, LLMProvider
from app.retrieval.retriever import RetrievedChunk, retrieve
from app.schemas import AskRequest, SummarizeRequest

router = APIRouter(tags=["answers"])

# Longest snippet we quote back for each cited source (characters).
_SNIPPET_LIMIT = 280


def _sse(event: str, data: object) -> str:
    """One Server-Sent Event: an `event:` name and one or more `data:` lines, then a blank line."""
    body = data if isinstance(data, str) else json.dumps(data)
    lines = "".join(f"data: {line}\n" for line in body.split("\n"))
    return f"event: {event}\n{lines}\n"


def _pages(chunk: RetrievedChunk) -> str:
    if chunk.page_start == chunk.page_end:
        return str(chunk.page_start)
    return f"{chunk.page_start}-{chunk.page_end}"


def _snippet(text: str) -> str:
    snippet = " ".join(text.split())  # collapse whitespace/newlines for a clean quote
    return snippet if len(snippet) <= _SNIPPET_LIMIT else snippet[:_SNIPPET_LIMIT].rstrip() + "…"


def _events(chunks: list[RetrievedChunk], prompt: Prompt | None, llm: LLMProvider) -> Iterator[str]:
    """Stream the answer, then the cited sources, then a final event.

    Runs after retrieval, so it needs no database session. `prompt` is None exactly when there
    are no chunks (empty library or no match): then we send the fixed 'not enough information'
    answer and make no LLM call.
    """
    if prompt is None:
        yield _sse("token", NO_ANSWER)
        yield _sse("sources", [])
        yield _sse("done", {})
        return

    pieces: list[str] = []
    try:
        for piece in llm.stream(prompt.system, prompt.user):
            pieces.append(piece)
            yield _sse("token", piece)
    except LLMError as exc:
        yield _sse("error", {"message": str(exc)})
        return

    answer = "".join(pieces)
    sources = [
        {
            "n": n,
            "paper": chunk.paper_title,
            "pages": _pages(chunk),
            "snippet": _snippet(chunk.text),
        }
        for n, chunk in used_sources(answer, chunks)
    ]
    yield _sse("sources", sources)
    yield _sse("done", {})


def _stream(
    chunks: list[RetrievedChunk], prompt: Prompt | None, llm: LLMProvider
) -> StreamingResponse:
    return StreamingResponse(
        _events(chunks, prompt, llm),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/ask")
def ask(
    body: AskRequest,
    session: SessionDep,
    embedder: EmbedderDep,
    settings: SettingsDep,
    llm: LLMProviderDep,
) -> StreamingResponse:
    """Answer a question over the uploaded papers, streaming tokens then cited sources (SSE)."""
    # Retrieve while the request's DB session is open; the stream below touches no database.
    chunks = retrieve(
        session,
        embedder,
        body.question,
        top_k=settings.retrieval_top_k,
        candidates=settings.retrieval_candidates,
    )
    prompt = build_prompt(body.question, chunks) if chunks else None
    return _stream(chunks, prompt, llm)


@router.post("/summarize")
def summarize(
    body: SummarizeRequest,
    session: SessionDep,
    embedder: EmbedderDep,
    settings: SettingsDep,
    llm: LLMProviderDep,
) -> StreamingResponse:
    """Stream a structured mini-review of a topic across the papers, with cited sources (SSE)."""
    chunks = retrieve(
        session,
        embedder,
        body.topic,
        top_k=settings.retrieval_top_k,
        candidates=settings.retrieval_candidates,
    )
    prompt = build_summary_prompt(body.topic, chunks) if chunks else None
    return _stream(chunks, prompt, llm)
