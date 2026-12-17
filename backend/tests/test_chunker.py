import re

import pytest

from app.embeddings.base import TokenSpan
from app.ingest.chunker import (
    JoinedPages,
    PageStart,
    TextChunk,
    chunk_pages,
    join_pages,
    page_at,
    window_starts,
)
from app.ingest.pdf import PageText

TWO_PAGES = [PageStart(0, 1), PageStart(5, 3)]  # "a b\n\nc d": page 2 was blank
THREE_PAGES = [PageStart(0, 1), PageStart(4, 2), PageStart(9, 4)]


@pytest.mark.parametrize(
    ("offset", "page_starts", "expected"),
    [
        (0, TWO_PAGES, 1),  # first character
        (2, TWO_PAGES, 1),
        (4, TWO_PAGES, 1),  # inside the separator: belongs to the page before
        (5, TWO_PAGES, 3),  # exactly on a page start
        (8, TWO_PAGES, 3),
        (3, [PageStart(0, 7)], 7),  # single page keeps its own number
        (2, THREE_PAGES, 1),
        (4, THREE_PAGES, 2),
        (6, THREE_PAGES, 2),  # between starts: the page you're in, not the next one
        (8, THREE_PAGES, 2),
        (9, THREE_PAGES, 4),
        (12, THREE_PAGES, 4),  # past the last start
    ],
)
def test_page_at(offset: int, page_starts: list[PageStart], expected: int):
    assert page_at(offset, page_starts) == expected


@pytest.mark.parametrize(
    ("pages", "expected"),
    [
        pytest.param([], JoinedPages("", []), id="no-pages"),
        pytest.param(
            [PageText(1, "a b")],
            JoinedPages("a b", [PageStart(0, 1)]),
            id="one-page",
        ),
        pytest.param(
            [PageText(1, "a b"), PageText(2, "c")],
            JoinedPages("a b\n\nc", [PageStart(0, 1), PageStart(5, 2)]),
            id="offset-points-at-text-not-separator",
        ),
        pytest.param(
            [PageText(1, "a b"), PageText(2, "   "), PageText(3, "c d")],
            JoinedPages("a b\n\nc d", [PageStart(0, 1), PageStart(5, 3)]),
            id="blank-middle-page-skipped",
        ),
        pytest.param(
            [PageText(1, ""), PageText(2, "x")],
            JoinedPages("x", [PageStart(0, 2)]),
            id="no-leading-separator",
        ),
        pytest.param(
            [PageText(7, "a")],
            JoinedPages("a", [PageStart(0, 7)]),
            id="uses-page-number-not-position",
        ),
        pytest.param(
            [PageText(1, "a"), PageText(2, "")],
            JoinedPages("a", [PageStart(0, 1)]),
            id="no-trailing-separator",
        ),
    ],
)
def test_join_pages(pages: list[PageText], expected: JoinedPages):
    assert join_pages(pages) == expected


@pytest.mark.parametrize(
    ("token_count", "max_tokens", "overlap", "expected"),
    [
        (10, 4, 1, [0, 3, 6]),
        (9, 4, 1, [0, 3, 6]),  # last window is shorter
        (4, 4, 1, [0]),  # exact fit: no redundant tail window
        (3, 4, 1, [0]),
        (1, 4, 1, [0]),  # a single token still gets a window
        (0, 4, 1, []),
        (5, 4, 0, [0, 4]),  # no overlap: the last token must not be dropped
        (20, 5, 2, [0, 3, 6, 9, 12, 15]),
    ],
)
def test_window_starts(token_count: int, max_tokens: int, overlap: int, expected: list[int]):
    assert window_starts(token_count, max_tokens, overlap) == expected


@pytest.mark.parametrize(("max_tokens", "overlap"), [(0, 0), (4, 4), (4, 5), (4, -1)])
def test_window_starts_rejects_invalid_settings(max_tokens: int, overlap: int):
    with pytest.raises(ValueError):
        window_starts(10, max_tokens, overlap)


def whitespace_tokens(text: str) -> list[TokenSpan]:
    """Stand-in tokenizer: every run of non-whitespace is one token."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def char_tokens(text: str) -> list[TokenSpan]:
    """Subword-like tokenizer: every non-space character is a token (no spaces between tokens)."""
    return [(i, i + 1) for i, ch in enumerate(text) if not ch.isspace()]


def chunk(pages: list[PageText], max_tokens: int, overlap: int) -> list[TextChunk]:
    return chunk_pages(pages, tokenize=whitespace_tokens, max_tokens=max_tokens, overlap=overlap)


def ten_tokens(n: int = 10) -> str:
    return " ".join(f"t{i}" for i in range(n))


def test_no_pages_gives_no_chunks():
    assert chunk([], max_tokens=4, overlap=1) == []


def test_blank_pages_give_no_chunks():
    assert chunk([PageText(1, ""), PageText(2, "   \n ")], max_tokens=4, overlap=1) == []


def test_short_page_is_one_chunk():
    result = chunk([PageText(1, "Attention is all you need.")], max_tokens=10, overlap=2)
    assert result == [
        TextChunk(
            index=0, text="Attention is all you need.", page_start=1, page_end=1, token_count=5
        )
    ]


def test_sliding_window_with_overlap():
    result = chunk([PageText(1, ten_tokens())], max_tokens=4, overlap=1)
    assert [c.text for c in result] == ["t0 t1 t2 t3", "t3 t4 t5 t6", "t6 t7 t8 t9"]
    assert [c.token_count for c in result] == [4, 4, 4]


def test_last_window_may_be_shorter():
    result = chunk([PageText(1, ten_tokens(9))], max_tokens=4, overlap=1)
    assert [c.text for c in result] == ["t0 t1 t2 t3", "t3 t4 t5 t6", "t6 t7 t8"]
    assert result[-1].token_count == 3


def test_exact_fit_has_no_redundant_tail_chunk():
    # A naive `range(0, n, step)` loop emits a second chunk "t3" that only repeats the overlap.
    result = chunk([PageText(1, ten_tokens(4))], max_tokens=4, overlap=1)
    assert [c.text for c in result] == ["t0 t1 t2 t3"]


def test_indexes_are_sequential_from_zero():
    result = chunk([PageText(1, ten_tokens(20))], max_tokens=5, overlap=2)
    assert [c.index for c in result] == list(range(len(result)))


def test_chunk_can_span_pages():
    result = chunk([PageText(1, "a b c"), PageText(2, "d e f")], max_tokens=4, overlap=0)
    assert result[0] == TextChunk(
        index=0, text="a b c\n\nd", page_start=1, page_end=2, token_count=4
    )
    assert result[1] == TextChunk(index=1, text="e f", page_start=2, page_end=2, token_count=2)


def test_empty_pages_are_skipped_but_page_numbers_are_kept():
    pages = [PageText(1, "a b"), PageText(2, ""), PageText(3, "c d")]
    result = chunk(pages, max_tokens=3, overlap=0)
    assert [(c.text, c.page_start, c.page_end) for c in result] == [
        ("a b\n\nc", 1, 3),
        ("d", 3, 3),
    ]


def test_original_whitespace_is_preserved():
    result = chunk([PageText(1, "line one\nline   two")], max_tokens=10, overlap=0)
    assert result[0].text == "line one\nline   two"


def test_text_is_sliced_from_source_not_rebuilt_from_tokens():
    # With subword tokens, joining tokens with spaces would produce "a b c d".
    result = chunk_pages([PageText(1, "abcdef")], tokenize=char_tokens, max_tokens=4, overlap=2)
    assert [c.text for c in result] == ["abcd", "cdef"]


@pytest.mark.parametrize(("max_tokens", "overlap"), [(0, 0), (4, 4), (4, 5), (4, -1)])
def test_invalid_window_settings_are_rejected(max_tokens: int, overlap: int):
    with pytest.raises(ValueError):
        chunk([PageText(1, ten_tokens())], max_tokens=max_tokens, overlap=overlap)
