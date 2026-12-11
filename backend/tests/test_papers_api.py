from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text

from app.api.deps import get_embedder
from app.config import Settings, get_settings
from app.main import create_app
from tests.support import FakeEmbedder, make_pdf

PAPER_PAGES = [
    "Attention Is All You Need\n\nThe dominant sequence transduction models are based on "
    "recurrent networks. We propose the Transformer, based solely on attention mechanisms.",
    "Results\n\nThe Transformer achieves 28.4 BLEU on English-to-German translation.",
]


# ---------- validation: no database needed ----------


@pytest.fixture
def bare_client() -> Iterator[TestClient]:
    """No lifespan (no `with`), so no DB or model load: only for requests rejected early."""
    app = create_app()
    app.dependency_overrides[get_embedder] = FakeEmbedder
    app.dependency_overrides[get_settings] = lambda: Settings(max_upload_mb=1)
    yield TestClient(app)


def test_upload_rejects_non_pdf(bare_client: TestClient):
    res = bare_client.post(
        "/papers", files={"file": ("notes.pdf", b"just text", "application/pdf")}
    )
    assert res.status_code == 415


def test_upload_rejects_oversized_file(bare_client: TestClient):
    too_big = b"%PDF-" + b"0" * (1024 * 1024)
    res = bare_client.post("/papers", files={"file": ("big.pdf", too_big, "application/pdf")})
    assert res.status_code == 413


# ---------- full flow against Postgres ----------


@pytest.fixture
def client(db: None) -> Iterator[TestClient]:
    with TestClient(create_app(embedder_factory=lambda _settings: FakeEmbedder())) as c:
        yield c


def upload(client: TestClient, pdf: bytes, name: str = "paper.pdf"):
    return client.post("/papers", files={"file": (name, pdf, "application/pdf")})


@pytest.mark.integration
def test_upload_then_paper_becomes_ready(client: TestClient):
    res = upload(client, make_pdf(PAPER_PAGES, title="Attention Is All You Need"))
    assert res.status_code == 202
    assert res.json()["status"] == "pending"

    # TestClient runs background tasks before returning, so processing is already done.
    paper = client.get(f"/papers/{res.json()['id']}").json()
    assert paper["status"] == "ready", paper["error"]
    assert paper["title"] == "Attention Is All You Need"
    assert paper["page_count"] == 2
    assert paper["chunk_count"] >= 1
    assert [p["id"] for p in client.get("/papers").json()] == [paper["id"]]


@pytest.mark.integration
def test_chunks_are_searchable_by_full_text(client: TestClient):
    from app.db import get_engine

    upload(client, make_pdf(PAPER_PAGES))
    with get_engine().connect() as conn:
        hits = conn.scalar(
            text(
                "SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery('english', 'translation')"
            )
        )
    assert hits and hits >= 1


@pytest.mark.integration
def test_duplicate_upload_conflicts(client: TestClient):
    pdf = make_pdf(PAPER_PAGES)
    assert upload(client, pdf).status_code == 202
    assert upload(client, pdf, name="copy.pdf").status_code == 409


@pytest.mark.integration
def test_pdf_without_text_fails_with_reason_and_can_be_retried(client: TestClient):
    blank = make_pdf(["", ""])
    paper_id = upload(client, blank).json()["id"]
    paper = client.get(f"/papers/{paper_id}").json()
    assert paper["status"] == "failed"
    assert "No extractable text" in paper["error"]
    # A failed paper doesn't block re-uploading the same file.
    assert upload(client, blank).status_code == 202


@pytest.mark.integration
def test_delete_removes_paper_and_chunks(client: TestClient):
    from app.db import get_session_factory
    from app.models import Chunk

    paper_id = upload(client, make_pdf(PAPER_PAGES)).json()["id"]
    assert client.delete(f"/papers/{paper_id}").status_code == 204
    assert client.get(f"/papers/{paper_id}").status_code == 404
    with get_session_factory()() as session:
        assert session.scalar(select(func.count()).select_from(Chunk)) == 0
