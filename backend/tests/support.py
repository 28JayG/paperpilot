"""Test helpers shared across test modules."""

import hashlib
import re
import uuid
from collections.abc import Iterator, Mapping, Sequence

from fpdf import FPDF
from sqlalchemy.orm import Session

from app.embeddings.base import TokenSpan
from app.models import EMBEDDING_DIM, Chunk, Paper, PaperStatus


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


def vec(**axes: float) -> list[float]:
    """A vector that is zero everywhere except the named axes, e.g. vec(a=1.0, b=0.5).

    Axes are named a, b, c, d: positions 0..3 of the 384 numbers. Easy to reason about:
    two vectors are similar when they share axes.
    """
    values = [0.0] * EMBEDDING_DIM
    for name, value in axes.items():
        values[ord(name) - ord("a")] = value
    return values


def _store(session: Session, rows: Sequence[tuple[str, str, list[float]]]) -> dict[str, int]:
    """Store one ready paper with a chunk per (label, text, embedding); returns {label: id}."""
    paper = Paper(
        title="A paper",
        filename="a.pdf",
        sha256=uuid.uuid4().hex + uuid.uuid4().hex,
        status=PaperStatus.READY,
    )
    chunks = {
        label: Chunk(
            chunk_index=i,
            page_start=1,
            page_end=1,
            text=text,
            token_count=1,
            embedding=embedding,
        )
        for i, (label, text, embedding) in enumerate(rows)
    }
    paper.chunks = list(chunks.values())
    session.add(paper)
    session.commit()
    return {label: chunk.id for label, chunk in chunks.items()}


def add_chunks(session: Session, embeddings: Mapping[str, list[float]]) -> dict[str, int]:
    """Chunks with chosen embeddings (their text is just their label)."""
    return _store(session, [(label, label, emb) for label, emb in embeddings.items()])


def add_texts(session: Session, texts: Mapping[str, str]) -> dict[str, int]:
    """Chunks with chosen text (all share one arbitrary embedding)."""
    return _store(session, [(label, text, vec(a=1.0)) for label, text in texts.items()])


class FakeLLM:
    """Stand-in LLMProvider: streams canned pieces and remembers what it was asked."""

    model_name = "fake-llm"

    def __init__(
        self, pieces: Sequence[str] = ("Hello", " world"), *, fail_with: Exception | None = None
    ) -> None:
        self.pieces = list(pieces)
        self.fail_with = fail_with
        self.calls: list[tuple[str, str]] = []

    def stream(self, system: str, user: str) -> Iterator[str]:
        self.calls.append((system, user))
        if self.fail_with is not None:
            raise self.fail_with
        yield from self.pieces
