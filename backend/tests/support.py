"""Test helpers shared across test modules."""

import hashlib
import re
from collections.abc import Sequence

from fpdf import FPDF

from app.embeddings.base import TokenSpan
from app.models import EMBEDDING_DIM


class FakeEmbedder:
    """Deterministic, dependency-free stand-in for the real model."""

    model_name = "fake-embedder"
    dimension = EMBEDDING_DIM
    max_input_tokens = 510

    def token_spans(self, text: str) -> list[TokenSpan]:
        return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        raw = [digest[i % len(digest)] - 127.5 for i in range(EMBEDDING_DIM)]
        norm = sum(x * x for x in raw) ** 0.5
        return [x / norm for x in raw]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def make_pdf(pages: Sequence[str], *, title: str | None = None) -> bytes:
    pdf = FPDF()
    if title is not None:
        pdf.set_title(title)
    pdf.set_font("Helvetica", size=11)
    for page_text in pages:
        pdf.add_page()
        if page_text:
            pdf.multi_cell(0, 6, page_text)
    return bytes(pdf.output())
