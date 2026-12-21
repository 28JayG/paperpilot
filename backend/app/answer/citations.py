"""Find which sources an answer actually cited, so we can show just those in the source list."""

import re
from collections.abc import Sequence

from app.retrieval.retriever import RetrievedChunk

# A citation is a bracketed 1-based number: [1], [12]. The model is told to write [1][3],
# never [1, 3], so a single number per bracket is all we parse.
_CITATION = re.compile(r"\[(\d+)\]")


def cited_source_numbers(answer: str, source_count: int) -> list[int]:
    """The source numbers cited in `answer`, in order of first appearance, each at most once.

    Numbers outside 1..source_count are ignored (the model may cite a source that doesn't
    exist). `source_count` is how many sources were given to the model.
    Raises ValueError if source_count is negative.
    """
    if source_count < 0:
        raise ValueError("source count cannot be negative")

    citations: list[int] = list(dict.fromkeys(int(m) for m in re.findall(_CITATION, answer)))

    return [x for x in citations if 0 < x <= source_count]


def used_sources(
    answer: str, sources: Sequence[RetrievedChunk]
) -> list[tuple[int, RetrievedChunk]]:
    """Pair each cited number with its source chunk, in citation order. Built on the above."""
    return [(n, sources[n - 1]) for n in cited_source_numbers(answer, len(sources))]
