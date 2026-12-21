import numpy as np
import pytest

from app.core.config import get_settings
from app.database import documents_repo as repo
from app.database.connection import get_conn
from app.embeddings.service import get_embedding_service
from app.ingestion.pipeline import IngestionPipeline

pytestmark = [pytest.mark.integration, pytest.mark.models]

V1 = """Travel Policy

Flights
Economy class is required for flights shorter than 6 hours. Business class may be booked for longer flights with director approval.

Hotels
Hotel stays are capped at $180 per night in all cities.
"""
V2 = V1.replace("$180 per night", "$220 per night")


def test_embeddings_are_normalised_and_query_compatible():
    service = get_embedding_service()
    docs = service.embed_documents(["Annual leave is 24 days.", "The robot arm lifts 12 kg."])
    query = service.embed_query("How many vacation days do I get?")
    assert docs.shape == (2, service.info.dimension) and query.shape == (service.info.dimension,)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-4)
    assert float(docs[0] @ query) > float(docs[1] @ query)


def test_corpus_ingested_with_metadata(corpus):
    with get_conn() as conn:
        docs = {d["filename"]: d for d in repo.list_documents(conn, "default")}
        assert set(corpus) <= set(docs)
        assert all(docs[name]["status"] == "ready" for name in corpus)
        handbook = docs["employee_handbook.pdf"]
        assert handbook["page_count"] == 3 and handbook["embedding_model"] == "BAAI/bge-base-en-v1.5"
        chunks = repo.list_chunks(conn, corpus["employee_handbook.pdf"])
        assert {c["page_number"] for c in chunks} == {1, 2, 3}
        assert any(c["section_heading"] == "3. Sick Leave" for c in chunks)
        status = repo.embedding_status(conn, repo.get_or_create_embedding_model(
            conn, get_embedding_service().info))
        assert status["current_chunks"] == status["embedded_with_active_model"] > 0
        assert status["documents_needing_reprocess"] == []


def test_duplicate_versioning_incremental_and_delete(db):
    # Small chunks so the two sections land in separate chunks.
    pipeline = IngestionPipeline(get_settings().model_copy(update={"chunk_size": 30, "chunk_overlap": 0}))
    first = pipeline.register_upload("alice", "travel.txt", "txt", V1.encode())
    assert first.outcome == "created"
    pipeline.process_version(first.document_id, first.version_id)

    # Same bytes again (even under another name) -> recognised as a duplicate.
    again = pipeline.register_upload("alice", "travel_copy.txt", "txt", V1.encode())
    assert again.outcome == "duplicate" and again.version_id is None
    assert again.document_id == first.document_id

    # Same filename, changed content -> version 2; only the changed chunk is embedded.
    second = pipeline.register_upload("alice", "travel.txt", "txt", V2.encode())
    assert second.outcome == "new_version" and second.document_id == first.document_id
    pipeline.process_version(second.document_id, second.version_id)
    with get_conn() as conn:
        versions = repo.list_versions(conn, first.document_id)
        assert [v["version_number"] for v in versions] == [2, 1]
        assert [v["is_current"] for v in versions] == [True, False]
        assert versions[0]["chunks_reused"] >= 1 and versions[0]["chunks_embedded"] == 1
        assert any("$220" in c["content"] for c in repo.list_chunks(conn, first.document_id))
        assert not any("$180" in c["content"] for c in repo.list_chunks(conn, first.document_id))

    # Reprocess with unchanged settings -> everything reused, nothing re-embedded.
    third = pipeline.register_reprocess(first.document_id)
    pipeline.process_version(third.document_id, third.version_id)
    with get_conn() as conn:
        latest = repo.list_versions(conn, first.document_id)[0]
        assert latest["version_number"] == 3 and latest["reason"] == "reprocess"
        assert latest["chunks_embedded"] == 0 and latest["chunks_reused"] == latest["chunk_count"]

        # Access control: another user cannot see alice's private document.
        assert repo.get_document(conn, first.document_id, "bob") is None
        assert repo.get_document(conn, first.document_id, "alice") is not None

    pipeline.delete_document(first.document_id)
    with get_conn() as conn:
        assert repo.get_document(conn, first.document_id, "alice") is None
        left = conn.execute(
            "SELECT count(*) AS n FROM document_chunks WHERE document_id = %s", (first.document_id,)
        ).fetchone()
        assert left["n"] == 0


def test_failed_processing_is_recorded(db):
    pipeline = IngestionPipeline()
    result = pipeline.register_upload("alice", "blank.txt", "txt", b"   \n  \n")
    pipeline.process_version(result.document_id, result.version_id)
    with get_conn() as conn:
        doc = repo.get_document(conn, result.document_id, "alice")
    assert doc["status"] == "failed" and "No extractable text" in doc["error"]
    pipeline.delete_document(result.document_id)


def test_concurrent_ingestion_does_not_deadlock(db):
    from concurrent.futures import ThreadPoolExecutor

    pipeline = IngestionPipeline()

    def ingest(i: int) -> str:
        text = f"Policy {i}\n\nRule number {i} says that team {i} meets on day {i} of every month.\n"
        result = pipeline.register_upload("carol", f"policy_{i}.txt", "txt", text.encode())
        pipeline.process_version(result.document_id, result.version_id)
        return result.document_id

    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = list(pool.map(ingest, range(6)))
    with get_conn() as conn:
        statuses = [repo.get_document(conn, i, "carol")["status"] for i in ids]
    assert statuses == ["ready"] * 6
    for i in ids:
        pipeline.delete_document(i)
