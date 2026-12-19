"""Hybrid retrieval: the 'R' in RAG. Question in, the most relevant chunks out."""

import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.embeddings import Embedder
from app.models import Chunk, Paper
from app.retrieval.fusion import DEFAULT_K, reciprocal_rank_fusion
from app.retrieval.search import text_search, vector_search

# pgvector's HNSW index looks at ~40 candidates per query (hnsw.ef_search), so asking either
# search for more than that would quietly return fewer rows than requested.
MAX_CANDIDATES = 40


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk plus everything needed to cite it."""

    chunk_id: int
    paper_id: uuid.UUID
    paper_title: str
    page_start: int
    page_end: int
    text: str
    score: float  # reciprocal-rank-fusion score: only meaningful for comparing within one result


def retrieve(
    session: Session,
    embedder: Embedder,
    question: str,
    *,
    top_k: int = 6,
    candidates: int = 20,
    rrf_k: int = DEFAULT_K,
) -> list[RetrievedChunk]:
    """The `top_k` chunks that best answer `question`, best first.

    Runs two searches over the whole library, each returning its `candidates` best chunks:
    vector search (matches meaning) and full-text search (matches words). Fuses the two ranked
    lists with reciprocal rank fusion and keeps the top `top_k`. Each result carries its paper
    title and page range so it can be cited. Returns [] when the library has nothing to match.

    Note the scores only rank chunks against each other: the best chunk of an unrelated
    question still comes back first. Deciding that the chunks don't actually answer the
    question is the answer step's job.

    Raises ValueError unless 1 <= top_k <= candidates <= MAX_CANDIDATES.
    """
    if not 1 <= top_k <= candidates <= MAX_CANDIDATES:
        raise ValueError(f"need 1 <= top_k <= candidates <= {MAX_CANDIDATES}")

    query_embedding = embedder.embed_query(question)
    by_meaning = vector_search(session, query_embedding, limit=candidates)
    by_words = text_search(session, question, limit=candidates)

    fused = reciprocal_rank_fusion([by_meaning, by_words], k=rrf_k)[:top_k]
    if not fused:
        return []

    # One query for every chunk and its paper's title (no per-chunk lookups).
    rows = session.execute(
        select(Chunk, Paper.title)
        .join(Paper, Chunk.paper_id == Paper.id)
        .where(Chunk.id.in_([chunk_id for chunk_id, _ in fused]))
    ).all()
    loaded = {chunk.id: (chunk, title) for chunk, title in rows}

    results: list[RetrievedChunk] = []
    for chunk_id, score in fused:
        chunk, title = loaded[chunk_id]
        results.append(
            RetrievedChunk(
                chunk_id=chunk.id,
                paper_id=chunk.paper_id,
                paper_title=title,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                text=chunk.text,
                score=score,
            )
        )
    return results
