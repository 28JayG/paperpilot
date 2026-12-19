import os
from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

DEFAULT_TEST_DB = "postgresql+psycopg://paperpilot:paperpilot@localhost:5433/paperpilot_test"


@pytest.fixture(scope="session")
def migrated_test_db() -> Iterator[str]:
    """A dedicated, freshly migrated `*_test` database. Never touches the dev database."""
    from alembic.config import Config

    from alembic import command
    from app.config import get_settings
    from app.db import get_engine, get_session_factory

    url = make_url(os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DB))
    assert url.database and url.database.endswith("_test"), "refusing to use a non-test database"

    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)'))
        conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    admin.dispose()

    os.environ["DATABASE_URL"] = url.render_as_string(hide_password=False)
    for cached in (get_settings, get_engine, get_session_factory):
        cached.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")  # also proves the migration runs cleanly
    yield os.environ["DATABASE_URL"]
    get_engine().dispose()


@pytest.fixture
def db(migrated_test_db: str) -> Iterator[None]:
    """Empty tables before each integration test."""
    from app.db import get_engine

    with get_engine().begin() as conn:
        conn.execute(text("TRUNCATE papers, chunks RESTART IDENTITY CASCADE"))
    yield


@pytest.fixture
def session(db: None) -> Iterator[Session]:
    """A database session on the emptied test tables."""
    from app.db import get_session_factory

    with get_session_factory()() as session:
        yield session
