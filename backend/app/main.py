"""FastAPI application factory."""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from app.api import ask, health, papers
from app.config import Settings, get_settings
from app.db import get_session_factory
from app.embeddings import Embedder, build_embedder
from app.ingest.pipeline import fail_interrupted_ingests
from app.llm import LLMProvider, build_llm_provider

logger = logging.getLogger("app")

EmbedderFactory = Callable[[Settings], Embedder]
LLMFactory = Callable[[Settings], LLMProvider]


def create_app(
    embedder_factory: EmbedderFactory = build_embedder,
    llm_factory: LLMFactory = build_llm_provider,
) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Both calls block (model load, DB I/O), so keep them off the event loop.
        app.state.embedder = await run_in_threadpool(embedder_factory, settings)
        app.state.llm = llm_factory(settings)
        interrupted = await run_in_threadpool(fail_interrupted_ingests, get_session_factory())
        if interrupted:
            logger.warning("Marked %d interrupted ingest(s) as failed", interrupted)
        yield

    app = FastAPI(title="PaperPilot API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(papers.router)
    app.include_router(ask.router)
    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# The Hugging Face hub logs every model-file request at INFO; keep only problems.
for noisy in ("httpx", "httpx2", "huggingface_hub"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
app = create_app()
