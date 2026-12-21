"""Shared FastAPI dependencies."""

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_session
from app.embeddings import Embedder
from app.llm import LLMProvider

SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_embedder(request: Request) -> Embedder:
    """The embedder is loaded once at startup (see app.main.lifespan) and shared."""
    embedder: Embedder = request.app.state.embedder
    return embedder


EmbedderDep = Annotated[Embedder, Depends(get_embedder)]


def get_llm(request: Request) -> LLMProvider:
    """The LLM provider is built once at startup (see app.main.lifespan) and shared."""
    provider: LLMProvider = request.app.state.llm
    return provider


LLMProviderDep = Annotated[LLMProvider, Depends(get_llm)]
