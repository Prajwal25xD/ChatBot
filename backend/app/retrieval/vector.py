"""Semantic search: cosine similarity over pgvector, scoped to the active embedding model."""
from __future__ import annotations

import numpy as np

from app.database.connection import get_conn
from app.retrieval.types import RetrievedChunk

CHUNK_SELECT = """
    c.id, c.document_id, c.chunk_index, c.content, c.page_number, c.section_heading,
    d.filename, d.doc_type, v.version_number, v.created_at AS version_created_at
"""
# Only chunks of each document's current version, and only documents the user may read.
CHUNK_SCOPE = """
    JOIN document_versions v ON v.id = c.version_id AND v.is_current
    JOIN documents d ON d.id = c.document_id
        AND (d.owner_id = %(user)s OR d.visibility = 'shared')
        AND (%(docs)s::uuid[] IS NULL OR d.id = ANY(%(docs)s::uuid[]))
"""


class VectorRetriever:
    def __init__(self, model_id: int, dimension: int) -> None:
        self.model_id = int(model_id)
        self.dimension = int(dimension)

    def search(self, query_embedding: np.ndarray, user: str, top_k: int,
               threshold: float = 0.0, document_ids: list[str] | None = None) -> list[RetrievedChunk]:
        if query_embedding.shape != (self.dimension,):
            raise ValueError(
                f"Query embedding has shape {query_embedding.shape}, expected ({self.dimension},): "
                "query and documents must be embedded with the same model."
            )
        # model_id / dimension are integers owned by this class; formatting them in
        # lets the planner use the matching partial HNSW index.
        vec = f"(e.embedding::vector({self.dimension}))"
        sql = f"""
            SELECT {CHUNK_SELECT}, 1 - ({vec} <=> %(q)s) AS score
            FROM document_embeddings e
            JOIN document_chunks c ON c.id = e.chunk_id
            {CHUNK_SCOPE}
            WHERE e.model_id = {self.model_id}
            ORDER BY {vec} <=> %(q)s
            LIMIT %(k)s
        """
        with get_conn() as conn:
            conn.execute(f"SET LOCAL hnsw.ef_search = {max(100, int(top_k) * 4)}")
            rows = conn.execute(
                sql, {"q": query_embedding, "user": user, "docs": document_ids, "k": top_k}
            ).fetchall()
        results = []
        for row in rows:
            if row["score"] < threshold:
                continue
            chunk = RetrievedChunk.from_row(row)
            chunk.vector_score = float(row["score"])
            chunk.vector_rank = len(results) + 1
            results.append(chunk)
        return results
