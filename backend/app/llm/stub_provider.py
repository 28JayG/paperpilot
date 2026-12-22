"""A deterministic LLMProvider for tests and demos: no network, no model, same answer every time.

Selected with LLM_PROVIDER=stub. It lets the end-to-end test exercise the whole upload -> ask ->
cited-answer flow without Ollama installed or a paid API key, and with no model randomness.
"""

from collections.abc import Iterator

# A canned answer split into streamed pieces. The citation marker [1] is deliberately split across
# two pieces so the "collect the whole answer, then find citations" path is exercised end to end.
# [1] always refers to the first retrieved source, which the endpoint only calls this with when at
# least one source was retrieved.
_PIECES: tuple[str, ...] = (
    "Based on the retrieved sources, ",
    "this is a deterministic stub answer used for testing and offline demos. ",
    "The first source supports the response ",
    "[",
    "1].",
)


class StubProvider:
    """Streams a fixed answer that cites the first source. Deterministic and dependency-free."""

    model_name = "stub"

    def stream(self, system: str, user: str) -> Iterator[str]:
        yield from _PIECES
