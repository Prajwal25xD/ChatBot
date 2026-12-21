"""SQL for documents, versions, chunks, embeddings and the embedding-model registry.

All statements are parameterised. The only values ever formatted into SQL
text are integers this module produces itself (model id, vector dimension).
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np
from psycopg import Connection
from psycopg.types.json import Jsonb

from app.embeddings.service import EmbeddingModelInfo
from app.ingestion.chunking import Chunk

DOC_COLUMNS = """
    d.id, d.owner_id, d.filename, d.doc_type, d.visibility, d.status, d.error,
    d.created_at, d.updated_at,
    v.id AS version_id, v.version_number, v.content_hash, v.file_size, v.page_count,
    v.chunk_count, v.chunks_embedded, v.chunks_reused, v.chunk_size, v.chunk_overlap,
    v.created_at AS version_created_at, m.name AS embedding_model
"""
DOC_FROM = """
    FROM documents d
    LEFT JOIN document_versions v ON v.document_id = d.id AND v.is_current
    LEFT JOIN embedding_models m ON m.id = v.embedding_model_id
"""
ACCESS = "(d.owner_id = %(user)s OR d.visibility = 'shared')"


# ------------------------------------------------------------ embedding models
_model_ids: dict[EmbeddingModelInfo, int] = {}
_model_lock = threading.Lock()


def get_or_create_embedding_model(conn: Connection, info: EmbeddingModelInfo) -> int:
    """Registers the model and its ANN index once per process.

    CREATE INDEX takes a table lock, so running it from concurrent ingestion
    transactions can deadlock; the result is cached and creation is serialised.
    """
    if info in _model_ids:
        return _model_ids[info]
    with _model_lock:
        if info not in _model_ids:
            _model_ids[info] = _register_embedding_model(conn, info)
    return _model_ids[info]


def _register_embedding_model(conn: Connection, info: EmbeddingModelInfo) -> int:
    row = conn.execute(
        """
        INSERT INTO embedding_models (name, version, dimension, normalized)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (name, version, dimension, normalized) DO UPDATE SET name = EXCLUDED.name
        RETURNING id
        """,
        (info.name, info.version, info.dimension, info.normalized),
    ).fetchone()
    model_id = int(row["id"])
    # One partial ANN index per model, typed to that model's dimension.
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw_m{model_id} ON document_embeddings "
        f"USING hnsw ((embedding::vector({int(info.dimension)})) vector_cosine_ops) "
        f"WHERE model_id = {model_id}"
    )
    return model_id


def embedding_status(conn: Connection, model_id: int) -> dict[str, Any]:
    """How many current chunks have vectors for the active model, and which
    documents were embedded with a different one (they need reprocessing)."""
    counts = conn.execute(
        """
        SELECT count(*) AS total, count(e.id) AS embedded
        FROM document_chunks c
        JOIN document_versions v ON v.id = c.version_id AND v.is_current
        LEFT JOIN document_embeddings e ON e.chunk_id = c.id AND e.model_id = %s
        """,
        (model_id,),
    ).fetchone()
    stale = conn.execute(
        """
        SELECT d.id, d.filename, m.name AS embedded_with
        FROM documents d
        JOIN document_versions v ON v.document_id = d.id AND v.is_current
        LEFT JOIN embedding_models m ON m.id = v.embedding_model_id
        WHERE d.status = 'ready' AND v.embedding_model_id IS DISTINCT FROM %s
        """,
        (model_id,),
    ).fetchall()
    return {
        "current_chunks": counts["total"],
        "embedded_with_active_model": counts["embedded"],
        "documents_needing_reprocess": stale,
    }


# ------------------------------------------------------------------- documents
def find_by_hash(conn: Connection, owner_id: str, content_hash: str) -> dict | None:
    return conn.execute(
        f"SELECT {DOC_COLUMNS} {DOC_FROM} WHERE d.owner_id = %s AND v.content_hash = %s LIMIT 1",
        (owner_id, content_hash),
    ).fetchone()


def find_by_filename(conn: Connection, owner_id: str, filename: str) -> dict | None:
    return conn.execute(
        f"SELECT {DOC_COLUMNS} {DOC_FROM} WHERE d.owner_id = %s AND d.filename = %s",
        (owner_id, filename),
    ).fetchone()


def get_document(conn: Connection, document_id: str, user: str) -> dict | None:
    return conn.execute(
        f"SELECT {DOC_COLUMNS} {DOC_FROM} WHERE d.id = %(id)s AND {ACCESS}",
        {"id": document_id, "user": user},
    ).fetchone()


def list_documents(conn: Connection, user: str) -> list[dict]:
    return conn.execute(
        f"SELECT {DOC_COLUMNS} {DOC_FROM} WHERE {ACCESS} ORDER BY d.updated_at DESC",
        {"user": user},
    ).fetchall()


def list_versions(conn: Connection, document_id: str) -> list[dict]:
    return conn.execute(
        """
        SELECT v.id, v.version_number, v.content_hash, v.file_size, v.page_count, v.chunk_count,
               v.chunks_embedded, v.chunks_reused, v.chunk_size, v.chunk_overlap, v.is_current,
               v.reason, v.created_at, m.name AS embedding_model
        FROM document_versions v
        LEFT JOIN embedding_models m ON m.id = v.embedding_model_id
        WHERE v.document_id = %s ORDER BY v.version_number DESC
        """,
        (document_id,),
    ).fetchall()


def create_document(conn: Connection, owner_id: str, filename: str, doc_type: str,
                    visibility: str) -> str:
    row = conn.execute(
        """
        INSERT INTO documents (owner_id, filename, doc_type, visibility, status)
        VALUES (%s, %s, %s, %s, 'pending') RETURNING id
        """,
        (owner_id, filename, doc_type, visibility),
    ).fetchone()
    return str(row["id"])


def set_status(conn: Connection, document_id: str, status: str, error: str | None = None) -> None:
    conn.execute(
        "UPDATE documents SET status = %s, error = %s, updated_at = now() WHERE id = %s",
        (status, error, document_id),
    )


def delete_document(conn: Connection, document_id: str) -> list[str]:
    """Deletes the document (cascading to versions, chunks, vectors). Returns stored file paths."""
    paths = [
        r["file_path"]
        for r in conn.execute(
            "SELECT DISTINCT file_path FROM document_versions WHERE document_id = %s",
            (document_id,),
        ).fetchall()
    ]
    conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
    return paths


# -------------------------------------------------------------------- versions
def create_version(conn: Connection, document_id: str, content_hash: str, file_path: str,
                   file_size: int, reason: str) -> dict:
    return conn.execute(
        """
        INSERT INTO document_versions (document_id, version_number, content_hash, file_path,
                                       file_size, reason)
        SELECT %s, coalesce(max(version_number), 0) + 1, %s, %s, %s, %s
        FROM document_versions WHERE document_id = %s
        RETURNING id, version_number
        """,
        (document_id, content_hash, file_path, file_size, reason, document_id),
    ).fetchone()


def current_version(conn: Connection, document_id: str) -> dict | None:
    return conn.execute(
        "SELECT * FROM document_versions WHERE document_id = %s AND is_current", (document_id,)
    ).fetchone()


def get_version(conn: Connection, version_id: str) -> dict | None:
    return conn.execute("SELECT * FROM document_versions WHERE id = %s", (version_id,)).fetchone()


def delete_version(conn: Connection, version_id: str) -> None:
    conn.execute("DELETE FROM document_versions WHERE id = %s", (version_id,))


def finalize_version(conn: Connection, document_id: str, version_id: str, *, page_count: int,
                     chunk_count: int, embedded: int, reused: int, chunk_size: int,
                     chunk_overlap: int, model_id: int) -> None:
    """Atomically makes `version_id` the current version of its document."""
    conn.execute(
        "UPDATE document_versions SET is_current = FALSE WHERE document_id = %s AND is_current",
        (document_id,),
    )
    conn.execute(
        """
        UPDATE document_versions
        SET is_current = TRUE, page_count = %s, chunk_count = %s, chunks_embedded = %s,
            chunks_reused = %s, chunk_size = %s, chunk_overlap = %s, embedding_model_id = %s
        WHERE id = %s
        """,
        (page_count, chunk_count, embedded, reused, chunk_size, chunk_overlap, model_id, version_id),
    )
    set_status(conn, document_id, "ready")


# ---------------------------------------------------------- chunks / embeddings
def insert_chunks(conn: Connection, document_id: str, version_id: str, chunks: list[Chunk]) -> list[str]:
    ids: list[str] = []
    with conn.cursor() as cur:
        for chunk in chunks:
            cur.execute(
                """
                INSERT INTO document_chunks (version_id, document_id, chunk_index, content,
                    content_hash, page_number, section_heading, token_count, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id
                """,
                (version_id, document_id, chunk.index, chunk.content, chunk.content_hash,
                 chunk.page_number, chunk.section_heading, chunk.token_count, Jsonb(chunk.metadata)),
            )
            ids.append(str(cur.fetchone()["id"]))
    return ids


def existing_embeddings_by_hash(conn: Connection, document_id: str, model_id: int,
                                hashes: list[str]) -> dict[str, str]:
    """Maps chunk content hash -> id of an older chunk of this document that
    already has a vector from the active model (so it need not be re-embedded)."""
    if not hashes:
        return {}
    rows = conn.execute(
        """
        SELECT DISTINCT ON (c.content_hash) c.content_hash, c.id
        FROM document_chunks c
        JOIN document_embeddings e ON e.chunk_id = c.id AND e.model_id = %s
        WHERE c.document_id = %s AND c.content_hash = ANY(%s)
        """,
        (model_id, document_id, hashes),
    ).fetchall()
    return {r["content_hash"]: str(r["id"]) for r in rows}


def copy_embedding(conn: Connection, source_chunk_id: str, target_chunk_id: str, model_id: int) -> None:
    conn.execute(
        """
        INSERT INTO document_embeddings (chunk_id, model_id, embedding)
        SELECT %s, model_id, embedding FROM document_embeddings
        WHERE chunk_id = %s AND model_id = %s
        ON CONFLICT (chunk_id, model_id) DO NOTHING
        """,
        (target_chunk_id, source_chunk_id, model_id),
    )


def insert_embeddings(conn: Connection, chunk_ids: list[str], vectors: np.ndarray, model_id: int) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO document_embeddings (chunk_id, model_id, embedding) VALUES (%s, %s, %s)
            ON CONFLICT (chunk_id, model_id) DO UPDATE SET embedding = EXCLUDED.embedding
            """,
            [(cid, model_id, vec) for cid, vec in zip(chunk_ids, vectors)],
        )


def list_chunks(conn: Connection, document_id: str, limit: int = 500) -> list[dict]:
    return conn.execute(
        """
        SELECT c.id, c.chunk_index, c.content, c.page_number, c.section_heading, c.token_count
        FROM document_chunks c
        JOIN document_versions v ON v.id = c.version_id AND v.is_current
        WHERE c.document_id = %s ORDER BY c.chunk_index LIMIT %s
        """,
        (document_id, limit),
    ).fetchall()
