"""Liveness/readiness probe for docker-compose, Render or Fly.io."""

from fastapi import APIRouter
from sqlalchemy import text

from app.api.deps import SessionDep

router = APIRouter(tags=["health"])


@router.get("/health")
def health(session: SessionDep) -> dict[str, str]:
    session.execute(text("SELECT 1"))  # fails (500) if the database is unreachable
    return {"status": "ok"}
