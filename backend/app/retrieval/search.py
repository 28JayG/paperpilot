"""The two ways we look for chunks: by meaning (vectors) and by words (full-text)."""

from collections.abc import Sequence

from sqlalchemy import Text, cast, func, select
from sqlalchemy.dialects.postgresql import TSQUERY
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


def text_search(session: Session, query: str, *, limit: int) -> list[int]:
    """Ids of the chunks containing the query's words, best match first.

    Matching is done on stemmed words with stop words dropped, using the same `english`
    configuration as the generated `tsv` column, so "mechanism" finds "mechanisms" and
    "the" finds nothing. A chunk matches if it contains ANY of the query's words (a question
    is not a list of required keywords); chunks containing more of them, or more often, rank
    higher (`ts_rank`). Ties are broken by id so results are deterministic.

    `plainto_tsquery` accepts any user text without raising on punctuation or operators.
    It joins the words with `&` (all required); we swap that for `|` (any).
    """
    all_words = func.plainto_tsquery("english", query)
    any_word = cast(func.replace(cast(all_words, Text), "&", "|"), TSQUERY)
    matches = Chunk.tsv.bool_op("@@")(any_word)
    rank = func.ts_rank(Chunk.tsv, any_word)
    stmt = select(Chunk.id).where(matches).order_by(rank.desc(), Chunk.id).limit(limit)
    return list(session.scalars(stmt))
