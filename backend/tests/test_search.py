from sqlalchemy.orm import Session

from app.retrieval.search import vector_search
from tests.support import add_chunks, vec

EMBEDDINGS = {
    "same-direction": vec(a=1.0),
    "partly-similar": vec(a=0.5, b=1.0),
    "unrelated": vec(c=1.0),
    "opposite": vec(a=-1.0),
}
QUERY = vec(a=1.0, b=0.3)


def test_closest_chunk_comes_first(session: Session) -> None:
    ids = add_chunks(session, EMBEDDINGS)
    assert vector_search(session, QUERY, limit=10) == [
        ids["same-direction"],
        ids["partly-similar"],
        ids["unrelated"],
        ids["opposite"],
    ]


def test_limit_keeps_only_the_best(session: Session) -> None:
    ids = add_chunks(session, EMBEDDINGS)
    assert vector_search(session, QUERY, limit=2) == [
        ids["same-direction"],
        ids["partly-similar"],
    ]


def test_length_of_the_vector_does_not_matter(session: Session) -> None:
    # Cosine compares direction only: a tiny vector pointing the same way still wins.
    ids = add_chunks(session, {"tiny-same-way": vec(a=0.001), "big-other-way": vec(b=100.0)})
    assert vector_search(session, vec(a=1.0), limit=1) == [ids["tiny-same-way"]]


def test_no_chunks_gives_no_results(session: Session) -> None:
    assert vector_search(session, QUERY, limit=5) == []
