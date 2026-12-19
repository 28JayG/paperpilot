import uuid
from collections.abc import Sequence

import pytest
from sqlalchemy.orm import Session

from app.models import Chunk, Paper, PaperStatus
from app.retrieval.retriever import MAX_CANDIDATES, retrieve
from tests.support import FakeEmbedder

TRANSFORMER = "The Transformer relies entirely on self-attention to compute representations."
HEADS = "Multi-head attention allows the model to attend to different positions."
BERT = "BERT is pretrained with masked language modelling on large corpora."
NOISE = "Photosynthesis converts light into chemical energy."

embedder = FakeEmbedder()


def add_paper(session: Session, title: str, chunks: Sequence[tuple[str, int, int]]) -> list[int]:
    """Store a ready paper; chunks are (text, page_start, page_end). Returns the chunk ids."""
    vectors = embedder.embed_documents([text for text, _, _ in chunks])
    paper = Paper(
        title=title,
        filename=f"{title}.pdf",
        sha256=uuid.uuid4().hex + uuid.uuid4().hex,
        status=PaperStatus.READY,
    )
    rows = [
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
    paper.chunks = rows
    session.add(paper)
    session.commit()
    return [row.id for row in rows]


@pytest.fixture
def library(session: Session) -> dict[str, int]:
    attention = add_paper(
        session, "Attention Is All You Need", [(TRANSFORMER, 3, 3), (HEADS, 4, 5)]
    )
    bert = add_paper(session, "BERT Pretraining", [(BERT, 2, 2), (NOISE, 9, 9)])
    return {"transformer": attention[0], "heads": attention[1], "bert": bert[0], "noise": bert[1]}


def test_chunk_matching_in_both_searches_comes_first(
    session: Session, library: dict[str, int]
) -> None:
    # The question is the chunk's exact text: identical vector and every word matches.
    results = retrieve(session, embedder, TRANSFORMER)
    assert results[0].chunk_id == library["transformer"]


def test_results_carry_what_is_needed_to_cite_them(
    session: Session, library: dict[str, int]
) -> None:
    first = retrieve(session, embedder, HEADS)[0]
    assert first.chunk_id == library["heads"]
    assert first.paper_title == "Attention Is All You Need"
    assert (first.page_start, first.page_end) == (4, 5)
    assert first.text == HEADS


def test_a_keyword_hit_is_pulled_to_the_top(session: Session, library: dict[str, int]) -> None:
    # Only the BERT chunk contains "masked", so it is in both lists while others are in one.
    results = retrieve(session, embedder, "masked")
    assert results[0].chunk_id == library["bert"]
    assert results[0].paper_title == "BERT Pretraining"


def test_top_k_limits_the_results_and_scores_never_increase(
    session: Session, library: dict[str, int]
) -> None:
    results = retrieve(session, embedder, TRANSFORMER, top_k=3)
    assert len(results) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_empty_library_gives_no_results(session: Session) -> None:
    assert retrieve(session, embedder, "anything at all") == []


@pytest.mark.parametrize(
    ("top_k", "candidates"),
    [(0, 20), (5, 4), (5, MAX_CANDIDATES + 1)],
    ids=["top_k-too-small", "fewer-candidates-than-top_k", "too-many-candidates"],
)
def test_invalid_limits_are_rejected(session: Session, top_k: int, candidates: int) -> None:
    with pytest.raises(ValueError):
        retrieve(session, embedder, "q", top_k=top_k, candidates=candidates)
