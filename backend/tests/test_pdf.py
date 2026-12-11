import pytest

from app.ingest.pdf import (
    ExtractedPdf,
    PageText,
    PdfExtractionError,
    clean_text,
    extract_pdf,
    guess_title,
)
from tests.support import make_pdf


def test_clean_text_rejoins_hyphenated_words_and_drops_nul():
    assert clean_text("retrie-\nval aug\x00mented") == "retrieval augmented"


def test_clean_text_collapses_blank_lines_and_trailing_spaces():
    assert clean_text("a  \n\n\n\nb\r\nc  ") == "a\n\nb\nc"


def test_clean_text_keeps_real_hyphens():
    assert clean_text("state-of-the-art") == "state-of-the-art"


def test_extract_pdf_returns_numbered_pages():
    extracted = extract_pdf(make_pdf(["First page text.", "Second page text."], title="T"))
    assert [p.number for p in extracted.pages] == [1, 2]
    assert "Second page" in extracted.pages[1].text
    assert extracted.metadata_title == "T"


def test_extract_pdf_rejects_non_pdf_bytes():
    with pytest.raises(PdfExtractionError, match="not a PDF"):
        extract_pdf(b"hello")


def test_extract_pdf_rejects_corrupt_pdf():
    with pytest.raises(PdfExtractionError):
        extract_pdf(b"%PDF-1.7\nthis is not really a pdf")


def _extracted(first_page: str, meta: str | None) -> ExtractedPdf:
    return ExtractedPdf(pages=[PageText(1, first_page)], metadata_title=meta)


@pytest.mark.parametrize(
    ("first_page", "meta", "expected"),
    [
        ("Ignored", "Attention Is All You Need", "Attention Is All You Need"),
        (
            "Deep Residual Learning\nKaiming He",
            "Microsoft Word - resnet.docx",
            "Deep Residual Learning",
        ),
        ("12\n\nBERT: Pre-training\nauthors", None, "BERT: Pre-training"),
        ("", "draft.pdf", "my-paper"),
    ],
    ids=["metadata", "junk-metadata", "first-line", "filename"],
)
def test_guess_title(first_page: str, meta: str | None, expected: str):
    assert guess_title(_extracted(first_page, meta), "my-paper.pdf") == expected
