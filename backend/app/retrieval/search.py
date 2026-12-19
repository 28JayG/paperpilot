"""The two ways we look for chunks: by meaning (vectors) and by words (full-text)."""

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Chunk


def vector_search(session: Session, query_embedding: Sequence[float], *, limit: int) -> list[int]:
    """Ids of the chunks whose embeddings are closest to `query_embedding`, best first.

    "Closest" is cosine distance (`<=>` in pgvector, = 1 - cosine similarity), the same
    measure the HNSW index was built for, so Postgres can use the index instead of comparing
    the query with every row. Returns at most `limit` ids; none if there are no chunks.
    """
    distance = Chunk.embedding.cosine_distance(query_embedding)
    return list(session.scalars(select(Chunk.id).order_by(distance).limit(limit)))
