import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session

from app.db import get_session_factory
from app.models import EMBEDDING_DIM, Chunk, Paper, PaperStatus
from app.retrieval.search import vector_search


def vec(**axes: float) -> list[float]:
    """A vector that is zero everywhere except the named axes, e.g. vec(a=1.0, b=0.5).

    Axes are named a, b, c, d: positions 0..3 of the 384 numbers. Easy to reason about:
    two vectors are similar when they share axes.
    """
    values = [0.0] * EMBEDDING_DIM
    for name, value in axes.items():
        values[ord(name) - ord("a")] = value
    return values


@pytest.fixture
def session(db: None) -> Iterator[Session]:
    with get_session_factory()() as session:
        yield session


def add_chunks(session: Session, embeddings: dict[str, list[float]]) -> dict[str, int]:
    """Store one paper with a chunk per entry; returns {label: chunk id}."""
    paper = Paper(
        title="A paper",
        filename="a.pdf",
        sha256=uuid.uuid4().hex + uuid.uuid4().hex,
        status=PaperStatus.READY,
    )
    chunks = {
        label: Chunk(
            chunk_index=i,
            page_start=1,
            page_end=1,
            text=label,
            token_count=1,
            embedding=embedding,
        )
        for i, (label, embedding) in enumerate(embeddings.items())
    }
    paper.chunks = list(chunks.values())
    session.add(paper)
    session.commit()
    return {label: chunk.id for label, chunk in chunks.items()}


EMBEDDINGS = {
    "same-direction": vec(a=1.0),
    "partly-similar": vec(a=0.5, b=1.0),
    "unrelated": vec(c=1.0),
    "opposite": vec(a=-1.0),
}
QUERY = vec(a=1.0, b=0.3)


def test_closest_chunk_comes_first(session: Session):
    ids = add_chunks(session, EMBEDDINGS)
    assert vector_search(session, QUERY, limit=10) == [
        ids["same-direction"],
        ids["partly-similar"],
        ids["unrelated"],
        ids["opposite"],
    ]


def test_limit_keeps_only_the_best(session: Session):
    ids = add_chunks(session, EMBEDDINGS)
    assert vector_search(session, QUERY, limit=2) == [
        ids["same-direction"],
        ids["partly-similar"],
    ]


def test_length_of_the_vector_does_not_matter(session: Session):
    # Cosine compares direction only: a tiny vector pointing the same way still wins.
    ids = add_chunks(session, {"tiny-same-way": vec(a=0.001), "big-other-way": vec(b=100.0)})
    assert vector_search(session, vec(a=1.0), limit=1) == [ids["tiny-same-way"]]


def test_no_chunks_gives_no_results(session: Session):
    assert vector_search(session, QUERY, limit=5) == []
