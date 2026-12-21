import json
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.llm.base import LLMError
from app.main import create_app
from app.models import Chunk, Paper, PaperStatus
from tests.support import FakeEmbedder, FakeLLM

CHUNK_TEXT = "The Transformer relies entirely on self-attention to compute representations."


def seed_paper(title: str, chunks: list[tuple[str, int, int]]) -> None:
    """Insert one ready paper with the given chunks, embedded by the fake embedder."""
    from app.db import get_session_factory

    embedder = FakeEmbedder()
    vectors = embedder.embed_documents([text for text, _, _ in chunks])
    with get_session_factory().begin() as session:
        paper = Paper(
            title=title,
            filename=f"{title}.pdf",
            sha256=uuid.uuid4().hex + uuid.uuid4().hex,
            status=PaperStatus.READY,
        )
        paper.chunks = [
            Chunk(
                chunk_index=i,
                page_start=start,
                page_end=end,
                text=text,
                token_count=1,
                embedding=vector,
            )
            for i, ((text, start, end), vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        session.add(paper)


def make_client(llm: FakeLLM) -> TestClient:
    return TestClient(
        create_app(embedder_factory=lambda _s: FakeEmbedder(), llm_factory=lambda _s: llm)
    )


def parse_events(body: str) -> list[tuple[str, str]]:
    """SSE text -> list of (event, data). Multiple data: lines are rejoined with newlines."""
    events: list[tuple[str, str]] = []
    for block in body.strip().split("\n\n"):
        event = ""
        data: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data.append(line[len("data: ") :])
        events.append((event, "\n".join(data)))
    return events


def tokens(events: list[tuple[str, str]]) -> str:
    return "".join(data for event, data in events if event == "token")


@pytest.fixture
def client(db: None) -> Iterator[TestClient]:
    llm = FakeLLM(pieces=["Transformers use attention ", "[1]", "."])
    with make_client(llm) as c:
        yield c


def test_streams_answer_tokens_then_cited_sources(client: TestClient) -> None:
    seed_paper("Attention Is All You Need", [(CHUNK_TEXT, 3, 4)])
    res = client.post("/ask", json={"question": CHUNK_TEXT})
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")

    events = parse_events(res.text)
    assert tokens(events) == "Transformers use attention [1]."

    sources_event = next(data for event, data in events if event == "sources")
    sources = json.loads(sources_event)
    assert sources == [
        {
            "n": 1,
            "paper": "Attention Is All You Need",
            "pages": "3-4",
            "snippet": CHUNK_TEXT,
        }
    ]
    assert events[-1][0] == "done"


def test_an_uncited_source_is_not_listed(db: None) -> None:
    # The model answers without any [n], so no sources are shown.
    llm = FakeLLM(pieces=["I'm not sure."])
    with make_client(llm) as client:
        seed_paper("A Paper", [(CHUNK_TEXT, 1, 1)])
        res = client.post("/ask", json={"question": CHUNK_TEXT})
    events = parse_events(res.text)
    assert tokens(events) == "I'm not sure."
    assert json.loads(next(d for e, d in events if e == "sources")) == []


def test_empty_library_answers_without_calling_the_model(db: None) -> None:
    llm = FakeLLM()
    with make_client(llm) as client:
        res = client.post("/ask", json={"question": "anything"})
    events = parse_events(res.text)
    assert "don't contain enough information" in tokens(events)
    assert json.loads(next(d for e, d in events if e == "sources")) == []
    assert events[-1][0] == "done"
    assert llm.calls == []  # no sources, so the LLM was never asked


def test_llm_failure_becomes_an_error_event(db: None) -> None:
    llm = FakeLLM(fail_with=LLMError("Ollama is not running"))
    with make_client(llm) as client:
        seed_paper("A Paper", [(CHUNK_TEXT, 1, 1)])
        res = client.post("/ask", json={"question": CHUNK_TEXT})
    events = parse_events(res.text)
    error = json.loads(next(d for e, d in events if e == "error"))
    assert error == {"message": "Ollama is not running"}
    assert all(event != "done" for event, _ in events)


def test_blank_question_is_rejected(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_summarize_streams_a_review_with_cited_sources(client: TestClient) -> None:
    seed_paper("Attention Is All You Need", [(CHUNK_TEXT, 3, 4)])
    res = client.post("/summarize", json={"topic": "self-attention"})
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")

    events = parse_events(res.text)
    assert tokens(events) == "Transformers use attention [1]."
    sources = json.loads(next(d for e, d in events if e == "sources"))
    assert sources[0]["n"] == 1
    assert sources[0]["paper"] == "Attention Is All You Need"
    assert events[-1][0] == "done"


def test_summarize_empty_library_answers_without_calling_the_model(db: None) -> None:
    llm = FakeLLM()
    with make_client(llm) as client:
        res = client.post("/summarize", json={"topic": "anything"})
    events = parse_events(res.text)
    assert "don't contain enough information" in tokens(events)
    assert llm.calls == []


def test_summarize_rejects_a_blank_topic(client: TestClient) -> None:
    assert client.post("/summarize", json={"topic": ""}).status_code == 422
