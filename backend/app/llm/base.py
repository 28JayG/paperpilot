"""The LLM interface the rest of the app depends on (swap providers by implementing it)."""

from collections.abc import Iterator
from typing import Protocol


class LLMError(Exception):
    """The provider could not produce an answer (bad key, rate limit, network, outage)."""


class LLMRefusal(LLMError):
    """The model declined to answer this request."""


class LLMProvider(Protocol):
    @property
    def model_name(self) -> str: ...

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield the answer as it is generated, a few words at a time.

        `system` holds the rules, `user` the question and its sources. May raise LLMError
        (including LLMRefusal) before the first piece or part-way through.
        """
        ...
