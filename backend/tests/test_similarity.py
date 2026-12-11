import math

import pytest

from app.embeddings.similarity import cosine_similarity


def test_identical_vectors():
    assert cosine_similarity([0.3, -1.2, 4.0], [0.3, -1.2, 4.0]) == pytest.approx(1.0)


def test_magnitude_is_ignored():
    assert cosine_similarity([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)


def test_orthogonal_vectors():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_opposite_vectors():
    assert cosine_similarity([1, 2], [-1, -2]) == pytest.approx(-1.0)


def test_known_angle():
    # 45 degrees between the x-axis and the diagonal.
    assert cosine_similarity([1, 0], [1, 1]) == pytest.approx(math.sqrt(2) / 2)


@pytest.mark.parametrize(
    ("a", "b"),
    [([], []), ([1, 2], [1, 2, 3]), ([0, 0], [1, 1]), ([1, 1], [0, 0])],
    ids=["empty", "length-mismatch", "zero-a", "zero-b"],
)
def test_undefined_inputs_raise(a: list[float], b: list[float]):
    with pytest.raises(ValueError):
        cosine_similarity(a, b)


@pytest.mark.model
def test_real_embeddings_rank_relevant_passage_higher():
    """Sanity check that the embedding model (and our query prefix) behave as expected."""
    from app.config import get_settings
    from app.embeddings import build_embedder

    embedder = build_embedder(get_settings())
    query = embedder.embed_query("How does the Transformer use attention?")
    relevant, unrelated = embedder.embed_documents(
        [
            "The Transformer dispenses with recurrence and relies entirely on self-attention "
            "to compute representations of its input and output.",
            "Photosynthesis converts light energy into chemical energy stored in glucose.",
        ]
    )
    assert cosine_similarity(query, relevant) > cosine_similarity(query, unrelated) + 0.1
    # Vectors are normalized, so cosine similarity equals the plain dot product here.
    assert cosine_similarity(query, relevant) == pytest.approx(
        sum(x * y for x, y in zip(query, relevant, strict=True)), abs=1e-5
    )
