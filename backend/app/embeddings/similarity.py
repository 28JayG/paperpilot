"""Vector similarity for sanity checks and evaluation. Search itself runs inside pgvector."""

import math
from collections.abc import Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine of the angle between `a` and `b`, in [-1, 1].

    Raises ValueError if the vectors are empty, differ in length, or either has zero magnitude
    (the angle is undefined).
    """
    if not a or not b:
        raise ValueError("Please provide arrays")
    if len(a) != len(b):
        raise ValueError("Both arrays should be same in length")

    dot = 0.0
    sq_sum_a = 0.0
    sq_sum_b = 0.0

    for x, y in zip(a, b, strict=True):
        dot += x * y
        sq_sum_a += x * x
        sq_sum_b += y * y

    denominator = math.sqrt(sq_sum_a) * math.sqrt(sq_sum_b)
    if denominator == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors")

    return dot / denominator
