"""Merge several ranked result lists into one (reciprocal rank fusion)."""

from collections.abc import Sequence

# Standard constant from the original RRF paper; larger values flatten the gap between ranks.
DEFAULT_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    *,
    k: int = DEFAULT_K,
) -> list[tuple[int, float]]:
    """Fuse ranked lists of chunk ids into one list of `(id, score)`, best first.

    Each ranking is a list of ids ordered best to worst, with no repeated id inside one list.
    An id's score is the sum, over every ranking that contains it, of `1 / (k + rank)` where
    `rank` is its 1-based position in that ranking. An id missing from a ranking adds nothing
    for that ranking. Only positions matter, never the original similarity or text-match scores.

    Ids with equal scores keep the order in which they first appear when the rankings are read
    in order. Raises ValueError if `k` is negative. No rankings (or only empty ones) -> [].
    """
    if k < 0:
        raise ValueError("k must not be negative")

    scores: dict[int, float] = {}

    for ranking in rankings:
        for position, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + position)

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
