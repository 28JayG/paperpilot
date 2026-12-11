"""The embedding interface the rest of the app depends on."""

from collections.abc import Sequence
from typing import Protocol

# (start, end) character offsets of one token in the source string, end exclusive.
TokenSpan = tuple[int, int]


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int:
        """Length of every vector this embedder returns."""
        ...

    @property
    def max_input_tokens(self) -> int:
        """Inputs longer than this are truncated by the model, i.e. their tail is ignored."""
        ...

    def token_spans(self, text: str) -> list[TokenSpan]:
        """Character spans of the model's tokens in `text` (no special tokens)."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages for storage. Vectors are L2-normalized."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query. Vectors are L2-normalized."""
        ...
