"""Ingest pipeline: PDF bytes -> pages -> chunks -> embeddings -> rows in Postgres."""

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from app.embeddings import Embedder
from app.ingest.chunker import chunk_pages
from app.ingest.pdf import PdfExtractionError, extract_pdf, guess_title
from app.models import Chunk, Paper, PaperStatus

logger = logging.getLogger(__name__)

# Errors we explain to the user verbatim; anything else is logged and reported generically.
_USER_FACING_ERRORS = (PdfExtractionError,)
_MAX_ERROR_LENGTH = 500


class NoTextError(PdfExtractionError):
    """The PDF has pages but no extractable text (typically a scanned document)."""


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    max_tokens: int
    overlap: int


def ingest_paper(
    paper_id: uuid.UUID,
    pdf_bytes: bytes,
    *,
    session_factory: sessionmaker[Session],
    embedder: Embedder,
    chunking: ChunkingConfig,
) -> None:
    """Process one uploaded paper. Never raises: failures are recorded on the paper row."""
    with session_factory.begin() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:  # deleted before we got to it
            return
        paper.status = PaperStatus.PROCESSING
        filename = paper.filename

    try:
        extracted = extract_pdf(pdf_bytes)
        chunks = chunk_pages(
            extracted.pages,
            tokenize=embedder.token_spans,
            max_tokens=chunking.max_tokens,
            overlap=chunking.overlap,
        )
        if not chunks:
            raise NoTextError("No extractable text found (is this a scanned PDF?)")
        vectors = embedder.embed_documents([c.text for c in chunks])

        with session_factory.begin() as session:
            paper = session.get(Paper, paper_id)
            if paper is None:
                return
            session.add_all(
                Chunk(
                    paper_id=paper_id,
                    chunk_index=c.index,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    text=c.text,
                    token_count=c.token_count,
                    embedding=vector,
                )
                for c, vector in zip(chunks, vectors, strict=True)
            )
            paper.title = guess_title(extracted, filename)
            paper.page_count = len(extracted.pages)
            paper.embedding_model = embedder.model_name
            paper.status = PaperStatus.READY
            paper.error = None
        logger.info("Ingested paper %s: %d chunks", paper_id, len(chunks))

    except Exception as exc:
        if isinstance(exc, _USER_FACING_ERRORS):
            message = str(exc)
            logger.warning("Paper %s rejected: %s", paper_id, message)
        else:
            message = "Processing failed due to an internal error"
            logger.exception("Paper %s failed to ingest", paper_id)
        _mark_failed(session_factory, paper_id, message[:_MAX_ERROR_LENGTH])


def _mark_failed(session_factory: sessionmaker[Session], paper_id: uuid.UUID, message: str) -> None:
    with session_factory.begin() as session:
        session.execute(
            update(Paper)
            .where(Paper.id == paper_id)
            .values(status=PaperStatus.FAILED, error=message)
        )


def fail_interrupted_ingests(session_factory: sessionmaker[Session]) -> int:
    """At startup: papers left pending/processing by a previous process will never finish."""
    with session_factory.begin() as session:
        failed_ids = session.scalars(
            update(Paper)
            .where(Paper.status.in_([PaperStatus.PENDING, PaperStatus.PROCESSING]))
            .values(status=PaperStatus.FAILED, error="Interrupted by a server restart; re-upload")
            .returning(Paper.id)
        ).all()
    return len(failed_ids)
