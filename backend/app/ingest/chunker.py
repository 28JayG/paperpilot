"""Split extracted pages into overlapping, token-bounded chunks for embedding."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from app.embeddings.base import TokenSpan
from app.ingest.pdf import PageText

# Placed between consecutive (non-empty) pages when they are joined into one document.
PAGE_SEPARATOR = "\n\n"

# Returns the (start, end) character span of every token in a string.
Tokenize = Callable[[str], list[TokenSpan]]


@dataclass(frozen=True, slots=True)
class TextChunk:
    index: int  # 0-based position within the paper
    text: str  # exact slice of the joined document (original whitespace preserved)
    page_start: int  # page of the chunk's first token
    page_end: int  # page of the chunk's last token
    token_count: int


def chunk_pages(
    pages: Sequence[PageText],
    *,
    tokenize: Tokenize,
    max_tokens: int,
    overlap: int,
) -> list[TextChunk]:
    """Chunk a paper with a sliding token window.

    Contract (pinned down by tests/test_chunker.py):
    - Pages whose text is empty or whitespace-only are skipped. The rest are joined with
      PAGE_SEPARATOR into one document, so a chunk may span pages.
    - Windows hold at most `max_tokens` tokens; each window starts `max_tokens - overlap`
      tokens after the previous one. Stop once a window contains the last token, so no
      chunk is fully contained in the one before it.
    - A chunk's text is the slice of the joined document from its first token's start to its
      last token's end. Never rebuild text by joining tokens.
    - Raises ValueError unless max_tokens >= 1 and 0 <= overlap < max_tokens.
    - No tokens at all -> empty list.
    """
    raise NotImplementedError("Your turn: implement chunk_pages (see LEARNING.md, Phase 1)")
