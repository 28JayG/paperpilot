"""PDF text extraction with pypdf."""

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PdfReadError

PDF_MAGIC = b"%PDF-"

_HYPHEN_LINEBREAK = re.compile(r"(\w)-\n(\w)")
_TRAILING_SPACES = re.compile(r"[ \t]+\n")
_MANY_BLANK_LINES = re.compile(r"\n{3,}")
# Titles that tools write into PDF metadata but which aren't the paper's title.
_JUNK_TITLE = re.compile(r"^(untitled|microsoft word\b|.*\.(docx?|pdf|tex|dvi)$)", re.IGNORECASE)


class PdfExtractionError(Exception):
    """The file could not be read as a PDF."""


@dataclass(frozen=True, slots=True)
class PageText:
    number: int  # 1-based, as printed in citations
    text: str


@dataclass(frozen=True, slots=True)
class ExtractedPdf:
    pages: list[PageText]
    metadata_title: str | None


def clean_text(raw: str) -> str:
    """Normalize pypdf output: drop NULs, re-join hyphenated words, tidy whitespace."""
    text = raw.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_LINEBREAK.sub(r"\1\2", text)
    text = _TRAILING_SPACES.sub("\n", text)
    text = _MANY_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def extract_pdf(data: bytes) -> ExtractedPdf:
    if not data.startswith(PDF_MAGIC):
        raise PdfExtractionError("File is not a PDF")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise PdfExtractionError("Encrypted PDFs are not supported")
        pages = [
            PageText(number=i, text=clean_text(page.extract_text() or ""))
            for i, page in enumerate(reader.pages, start=1)
        ]
        meta_title = reader.metadata.title if reader.metadata else None
    except PdfReadError as exc:
        raise PdfExtractionError(f"Unreadable PDF: {exc}") from exc
    return ExtractedPdf(pages=pages, metadata_title=meta_title)


def guess_title(extracted: ExtractedPdf, filename: str) -> str:
    """Best-effort paper title: usable metadata, else first substantial line, else file name."""
    meta = (extracted.metadata_title or "").strip()
    if len(meta) >= 4 and not _JUNK_TITLE.match(meta):
        return meta
    for page in extracted.pages[:1]:
        for line in page.text.splitlines():
            candidate = line.strip()
            if 4 <= len(candidate) <= 200 and any(c.isalpha() for c in candidate):
                return candidate
    return PurePath(filename).stem or "Untitled paper"
