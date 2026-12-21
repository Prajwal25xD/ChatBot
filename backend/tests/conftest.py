"""Test configuration.

Tiers (pytest markers):
  (none)       pure unit tests - no services needed
  integration  needs PostgreSQL + pgvector (uses a separate `rag_test` database)
  models       needs the embedding / reranker / NLI models (downloaded on first use)
  llm          needs a reachable LLM (Ollama by default)

Tiers whose service is unreachable are skipped, not failed.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(REPO / "evaluation"))

BASE_URL = os.environ.get("TEST_DATABASE_SERVER", "postgresql://rag:rag_local_dev@localhost:5433")
os.environ["DATABASE_URL"] = f"{BASE_URL}/rag_test"
os.environ["STORAGE_DIR"] = tempfile.mkdtemp(prefix="rag_test_storage_")
os.environ["RATE_LIMIT_PER_MINUTE"] = "0"
os.environ["API_KEY"] = ""


def pytest_configure(config):
    for marker in ("integration", "models", "llm"):
        config.addinivalue_line("markers", f"{marker}: see tests/conftest.py")


def _db_available() -> bool:
    try:
        import psycopg

        with psycopg.connect(f"{BASE_URL}/postgres", autocommit=True, connect_timeout=3) as conn:
            if not conn.execute("SELECT 1 FROM pg_database WHERE datname = 'rag_test'").fetchone():
                conn.execute("CREATE DATABASE rag_test")
        return True
    except Exception:
        return False


def _llm_available() -> bool:
    try:
        from app.generation.llm import get_llm

        return get_llm().is_available()
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    checks = {"integration": None, "llm": None}
    for item in items:
        for marker, probe in (("integration", _db_available), ("llm", _llm_available)):
            if marker in item.keywords:
                if checks[marker] is None:
                    checks[marker] = probe()
                if not checks[marker]:
                    item.add_marker(pytest.mark.skip(reason=f"{marker} service not reachable"))


@pytest.fixture(scope="session")
def db():
    """Fresh schema in the test database for the whole session."""
    import psycopg

    from app.core.config import get_settings
    from app.database.connection import close_db, init_db

    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
    from app.database import documents_repo

    documents_repo._model_ids.clear()  # the schema was just recreated
    init_db()
    yield
    close_db()


@pytest.fixture(scope="session")
def sample_docs() -> Path:
    import make_sample_docs

    return make_sample_docs.main(Path(tempfile.mkdtemp(prefix="rag_test_docs_")))


@pytest.fixture(scope="session")
def corpus(db, sample_docs):
    """Ingests the whole sample corpus once. Returns {filename: document_id}."""
    from app.ingestion.pipeline import IngestionPipeline

    pipeline = IngestionPipeline()
    ids = {}
    for path in sorted(sample_docs.iterdir()):
        result = pipeline.register_upload(
            "default", path.name, path.suffix.lstrip("."), path.read_bytes()
        )
        pipeline.process_version(result.document_id, result.version_id)
        ids[path.name] = result.document_id
    return ids
