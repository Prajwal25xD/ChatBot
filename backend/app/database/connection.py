"""PostgreSQL connection pool (psycopg 3) with pgvector support."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.config import get_settings
from app.core.logging import get_logger, log_event

logger = get_logger(__name__)
_pool: ConnectionPool | None = None


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)


def init_db() -> None:
    """Applies the (idempotent) schema, then opens the pool."""
    global _pool
    settings = get_settings()
    schema = Path(settings.schema_path).read_text(encoding="utf-8")
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute(schema)
    if _pool is None:
        _pool = ConnectionPool(
            settings.database_url,
            min_size=settings.db_pool_min,
            max_size=settings.db_pool_max,
            configure=_configure,
            kwargs={"row_factory": dict_row},
            open=True,
        )
    log_event(logger, "database_ready")


def close_db() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def get_conn() -> Iterator[psycopg.Connection]:
    """Yields a pooled connection; commits on success, rolls back on error."""
    if _pool is None:
        init_db()
    assert _pool is not None
    with _pool.connection() as conn:
        yield conn
