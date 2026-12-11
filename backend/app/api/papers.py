"""Paper library endpoints: upload, list, inspect, delete."""

import hashlib
import uuid
from pathlib import PurePath

from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import EmbedderDep, SessionDep, SettingsDep
from app.db import get_session_factory
from app.ingest.pdf import PDF_MAGIC
from app.ingest.pipeline import ChunkingConfig, ingest_paper
from app.models import Chunk, Paper, PaperStatus
from app.schemas import ErrorOut, PaperDetail, PaperOut

router = APIRouter(prefix="/papers", tags=["papers"])


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=PaperOut,
    responses={
        409: {"model": ErrorOut, "description": "This exact file was already uploaded"},
        413: {"model": ErrorOut, "description": "File too large"},
        415: {"model": ErrorOut, "description": "Not a PDF"},
    },
)
def upload_paper(
    file: UploadFile,
    background: BackgroundTasks,
    session: SessionDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
) -> Paper:
    """Accept a PDF and process it in the background. Poll GET /papers/{id} for status."""
    # Read one byte past the limit so we can tell "exactly at the limit" from "over it".
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"PDF exceeds {settings.max_upload_mb} MB"
        )
    # Trust the bytes, not the client's Content-Type header.
    if not data.startswith(PDF_MAGIC):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only PDF files are accepted")

    digest = hashlib.sha256(data).hexdigest()
    existing = session.scalar(select(Paper).where(Paper.sha256 == digest))
    if existing is not None:
        if existing.status != PaperStatus.FAILED:
            raise HTTPException(status.HTTP_409_CONFLICT, f"Already uploaded as “{existing.title}”")
        session.delete(existing)  # a failed earlier attempt: allow a retry
        session.flush()

    filename = PurePath(file.filename or "paper.pdf").name
    paper = Paper(
        id=uuid.uuid4(),
        title=PurePath(filename).stem,  # replaced by the real title once parsed
        filename=filename,
        sha256=digest,
        status=PaperStatus.PENDING,
    )
    session.add(paper)
    try:
        session.commit()
    except IntegrityError as exc:  # two identical uploads raced past the check above
        session.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "This PDF is already being uploaded") from exc

    background.add_task(
        ingest_paper,
        paper.id,
        data,
        session_factory=get_session_factory(),
        embedder=embedder,
        chunking=ChunkingConfig(settings.chunk_max_tokens, settings.chunk_overlap_tokens),
    )
    return paper


@router.get("", response_model=list[PaperOut])
def list_papers(session: SessionDep) -> list[Paper]:
    return list(session.scalars(select(Paper).order_by(Paper.created_at.desc())))


@router.get("/{paper_id}", response_model=PaperDetail, responses={404: {"model": ErrorOut}})
def get_paper(paper_id: uuid.UUID, session: SessionDep) -> PaperDetail:
    paper = _get_or_404(session, paper_id)
    chunk_count = session.scalar(
        select(func.count()).select_from(Chunk).where(Chunk.paper_id == paper_id)
    )
    return PaperDetail.model_validate(
        {**PaperOut.model_validate(paper).model_dump(), "chunk_count": chunk_count or 0}
    )


@router.delete(
    "/{paper_id}", status_code=status.HTTP_204_NO_CONTENT, responses={404: {"model": ErrorOut}}
)
def delete_paper(paper_id: uuid.UUID, session: SessionDep) -> None:
    session.delete(_get_or_404(session, paper_id))  # chunks go with it (ON DELETE CASCADE)
    session.commit()


def _get_or_404(session: Session, paper_id: uuid.UUID) -> Paper:
    paper = session.get(Paper, paper_id)
    if paper is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Paper not found")
    return paper
