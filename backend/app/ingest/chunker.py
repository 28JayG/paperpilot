"""Split extracted pages into overlapping, token-bounded chunks for embedding."""

from bisect import bisect_right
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


def window_starts(token_count: int, max_tokens: int, overlap: int) -> list[int]:
    """Start index of every sliding window over `token_count` tokens.

    A window starting at `s` covers tokens `s` to `s + max_tokens - 1`. Each window starts
    `max_tokens - overlap` after the previous one, and the last window is the first one that
    contains the final token. Raises ValueError unless max_tokens >= 1 and
    0 <= overlap < max_tokens.
    """
    if max_tokens <= 0:
        raise ValueError("window too small")
    if overlap < 0:
        raise ValueError("negative overlap")
    if overlap >= max_tokens:
        raise ValueError("overlap cannot be greater than or equal max_tokens")

    cut_index = 0
    cuts: list[int] = []

    while cut_index < token_count:
        cuts.append(cut_index)
        if cut_index + max_tokens >= token_count:
            break
        cut_index += max_tokens - overlap

    return cuts


@dataclass(frozen=True, slots=True)
class PageStart:
    offset: int  # index in the joined text where this page's text begins
    page: int  # the page's own number (PageText.number), not its position in the list


@dataclass(frozen=True, slots=True)
class JoinedPages:
    text: str
    page_starts: list[PageStart]  # one per kept page, in order


def join_pages(pages: Sequence[PageText]) -> JoinedPages:
    """Join the non-blank pages into one text, recording where each page begins.

    Pages whose text is empty or whitespace-only are skipped. PAGE_SEPARATOR goes only
    between kept pages (never leading or trailing), and each PageStart.offset points at the
    page's first character, not at the separator before it.
    """
    document = ""
    page_starts: list[PageStart] = []

    for page in pages:
        if not page.text.strip():  # blank page: nothing to index
            continue

        if page_starts:  # only *between* kept pages
            document += PAGE_SEPARATOR
        page_starts.append(PageStart(offset=len(document), page=page.number))  # text goes here
        document += page.text

    return JoinedPages(text=document, page_starts=page_starts)


def page_at(offset: int, page_starts: Sequence[PageStart]) -> int:
    """Page number of the page containing character `offset` of the joined text.

    That is the `page` of the last PageStart whose offset is <= `offset`; a separator between
    two pages belongs to the page before it. `page_starts` must be sorted by offset, non-empty,
    and start at offset 0 (as join_pages returns it).
    """
    index = bisect_right(page_starts, offset, key=lambda ps: ps.offset) - 1
    return page_starts[index].page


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
    joined_pages = join_pages(pages)

    tokens = tokenize(joined_pages.text)

    windows = window_starts(token_count=len(tokens), max_tokens=max_tokens, overlap=overlap)

    text_chunks: list[TextChunk] = []

    for position, window_start in enumerate(windows):
        window_tokens = tokens[window_start : window_start + max_tokens]
        window_end = window_tokens.copy().pop()
        text = joined_pages.text[window_tokens[0][0] : window_end[1]]
        page_start = page_at(window_tokens[0][0], joined_pages.page_starts)
        page_end = page_at(window_end[1], joined_pages.page_starts)
        text_chunks.append(
            TextChunk(
                index=position,
                text=text,
                page_start=page_start,
                page_end=page_end,
                token_count=len(window_tokens),
            )
        )

    return text_chunks
