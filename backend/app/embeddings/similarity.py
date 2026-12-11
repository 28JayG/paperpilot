"""Vector similarity for sanity checks and evaluation. Search itself runs inside pgvector."""

from collections.abc import Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine of the angle between `a` and `b`, in [-1, 1].

    Raises ValueError if the vectors are empty, differ in length, or either has zero magnitude
    (the angle is undefined).
    """
    raise NotImplementedError("Your turn: implement cosine_similarity (see LEARNING.md, Phase 1)")
