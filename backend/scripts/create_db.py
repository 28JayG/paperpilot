"""Create (or recreate) the database named in DATABASE_URL. Used by the Playwright E2E setup.

Guardrail: refuses any database whose name does not end in `_e2e` or `_test`, so it can never
drop the dev database by accident.

    DATABASE_URL=postgresql+psycopg://.../paperpilot_e2e uv run python scripts/create_db.py
"""

import os

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url


def main() -> int:
    url = make_url(os.environ["DATABASE_URL"])
    name = url.database
    assert name and (name.endswith("_e2e") or name.endswith("_test")), (
        f"refusing to (re)create a non-e2e/test database: {name!r}"
    )

    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    admin.dispose()
    print(f"created database {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
