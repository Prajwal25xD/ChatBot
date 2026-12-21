"""Keyword search on PostgreSQL full-text search.

Ranking is BM25-*style*, not BM25: `ts_rank_cd` with length normalisation (1)
and saturation (32) rewards term coverage and proximity and dampens long
chunks, but it has no corpus-wide IDF. The class exposes the same `search`
signature as the vector retriever, so a true BM25 backend (ParadeDB, an
external index) can replace it without touching the rest of the pipeline.
"""
from __future__ import annotations

from app.database.connection import get_conn
from app.retrieval.types import RetrievedChunk
from app.retrieval.vector import CHUNK_SCOPE, CHUNK_SELECT


class KeywordRetriever:
    def search(self, query: str, user: str, top_k: int,
               document_ids: list[str] | None = None) -> list[RetrievedChunk]:
        # any_term: OR of the query's terms, so a natural-language question still
        #           matches chunks that contain only some of its words.
        # all_terms: AND / quoted-phrase query; chunks matching it get a bonus.
        sql = f"""
            WITH q AS (
                SELECT NULLIF(replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | '), '')::tsquery
                           AS any_term,
                       websearch_to_tsquery('english', %(q)s) AS all_terms
            )
            SELECT {CHUNK_SELECT},
                   ts_rank_cd(c.tsv, q.any_term, 1 | 32)
                     + CASE WHEN c.tsv @@ q.all_terms
                            THEN ts_rank_cd(c.tsv, q.all_terms, 1 | 32) ELSE 0 END AS score
            FROM q
            JOIN document_chunks c ON c.tsv @@ q.any_term
            {CHUNK_SCOPE}
            ORDER BY score DESC, c.id
            LIMIT %(k)s
        """
        with get_conn() as conn:
            rows = conn.execute(
                sql, {"q": query, "user": user, "docs": document_ids, "k": top_k}
            ).fetchall()
        results = []
        for rank, row in enumerate(rows, start=1):
            chunk = RetrievedChunk.from_row(row)
            chunk.keyword_score = float(row["score"])
            chunk.keyword_rank = rank
            results.append(chunk)
        return results
