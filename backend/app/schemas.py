"""API request/response shapes (the public contract; ORM models stay internal)."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models import PaperStatus


class PaperOut(BaseModel):
    # from_attributes: build from an ORM object (`PaperOut.model_validate(paper)`).
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    filename: str
    status: PaperStatus
    error: str | None
    page_count: int | None
    created_at: datetime
    updated_at: datetime


class PaperDetail(PaperOut):
    chunk_count: int


class ErrorOut(BaseModel):
    detail: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class SummarizeRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=200)
