"""Measure retrieval quality against a known corpus.

Ingests a small fixed corpus into an isolated `*_eval` database, runs each evaluation question
through the real hybrid retriever, and reports how often the correct source is retrieved.

    uv run python -m eval.run              # uses the default top_k
    uv run python -m eval.run --top-k 3    # stricter: only the top 3 chunks count

Needs Postgres running (`docker compose up -d db`). It never touches the dev database.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fpdf import FPDF
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from eval.corpus import CORPUS, CorpusPaper
from eval.dataset import DATASET

if TYPE_CHECKING:
    from app.embeddings import Embedder

DEFAULT_EVAL_DB = "postgresql+psycopg://paperpilot:paperpilot@localhost:5433/paperpilot_eval"


def _bootstrap_eval_db() -> None:
    """Create a fresh, migrated `*_eval` database and point the app's settings at it."""
    from alembic.config import Config

    from alembic import command
    from app.config import get_settings
    from app.db import get_engine, get_session_factory

    url = make_url(os.environ.get("EVAL_DATABASE_URL", DEFAULT_EVAL_DB))
    assert url.database and url.database.endswith("_eval"), "refusing to use a non-eval database"

    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)'))
        conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    admin.dispose()

    os.environ["DATABASE_URL"] = url.render_as_string(hide_password=False)
    for cached in (get_settings, get_engine, get_session_factory):
        cached.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")


def _make_pdf(paper: CorpusPaper) -> bytes:
    pdf = FPDF()
    pdf.set_title(paper.title)
    pdf.set_font("Helvetica", size=11)
    for page_text in paper.pages:
        pdf.add_page()
        pdf.multi_cell(0, 6, page_text)
    return bytes(pdf.output())


def _ingest_corpus(
    session_factory: sessionmaker[Session], embedder: Embedder
) -> dict[str, uuid.UUID]:
    """Ingest every corpus paper through the real pipeline; return corpus key -> paper id."""
    from app.config import get_settings
    from app.ingest.pipeline import ChunkingConfig, ingest_paper
    from app.models import Paper, PaperStatus

    settings = get_settings()
    chunking = ChunkingConfig(
        max_tokens=settings.chunk_max_tokens, overlap=settings.chunk_overlap_tokens
    )

    key_to_id: dict[str, uuid.UUID] = {}
    for paper in CORPUS:
        pdf_bytes = _make_pdf(paper)
        sha = hashlib.sha256(pdf_bytes).hexdigest()
        with session_factory.begin() as session:
            row = Paper(
                title=paper.title,
                filename=f"{paper.key}.pdf",
                sha256=sha,
                status=PaperStatus.PENDING,
            )
            session.add(row)
            session.flush()
            paper_id = row.id
        ingest_paper(
            paper_id,
            pdf_bytes,
            session_factory=session_factory,
            embedder=embedder,
            chunking=chunking,
        )
        key_to_id[paper.key] = paper_id
    return key_to_id


@dataclass(frozen=True, slots=True)
class CaseResult:
    question: str
    expected: str
    hit: bool
    rank: int | None  # 1-based rank of the first correct chunk, or None if not retrieved


def _evaluate(top_k: int) -> list[CaseResult]:
    from app.config import get_settings
    from app.db import get_session_factory
    from app.embeddings import build_embedder
    from app.retrieval.retriever import retrieve

    embedder = build_embedder(get_settings())
    session_factory = get_session_factory()
    key_to_id = _ingest_corpus(session_factory, embedder)

    results: list[CaseResult] = []
    with session_factory() as session:
        for case in DATASET:
            chunks = retrieve(session, embedder, case.question, top_k=top_k)
            expected_id = key_to_id[case.expected]
            rank = next(
                (i for i, chunk in enumerate(chunks, start=1) if chunk.paper_id == expected_id),
                None,
            )
            results.append(
                CaseResult(case.question, case.expected, hit=rank is not None, rank=rank)
            )
    return results


def _report(results: list[CaseResult], top_k: int) -> None:
    hits = sum(r.hit for r in results)
    total = len(results)
    # Mean Reciprocal Rank: average of 1/rank of the first correct result (0 when missed).
    mrr = sum(1.0 / r.rank for r in results if r.rank is not None) / total

    print(f"\nRetrieval evaluation  (top_k = {top_k}, {total} questions)\n")
    print(f"  {'hit':>3}  {'rank':>4}  {'expected':<12}  question")
    print(f"  {'-' * 3}  {'-' * 4}  {'-' * 12}  {'-' * 40}")
    for r in results:
        mark = "ok" if r.hit else "MISS"
        rank = str(r.rank) if r.rank is not None else "-"
        print(f"  {mark:>3}  {rank:>4}  {r.expected:<12}  {r.question}")

    print(f"\n  Hit rate (correct paper in top {top_k}): {hits}/{total}  ({hits / total:.0%})")
    print(f"  Mean reciprocal rank:                   {mrr:.3f}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality.")
    parser.add_argument(
        "--top-k", type=int, default=None, help="chunks to retrieve (default: from settings)"
    )
    args = parser.parse_args()

    _bootstrap_eval_db()
    from app.config import get_settings

    top_k = args.top_k if args.top_k is not None else get_settings().retrieval_top_k
    results = _evaluate(top_k)
    _report(results, top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
