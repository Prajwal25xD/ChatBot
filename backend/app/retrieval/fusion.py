"""Reciprocal Rank Fusion."""
from __future__ import annotations

from app.retrieval.types import RetrievedChunk


def reciprocal_rank_fusion(ranked_lists: list[tuple[list[RetrievedChunk], float]],
                           k: int = 60, top_k: int | None = None) -> list[RetrievedChunk]:
    """Fuses ranked lists into one, de-duplicated by chunk id.

    score(chunk) = sum over lists of weight / (k + rank_in_list)

    Only ranks are used, so the (incomparable) raw scores of the vector and
    keyword retrievers never need calibrating against each other.
    """
    merged: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}
    for results, weight in ranked_lists:
        for rank, chunk in enumerate(results, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + weight / (k + rank)
            kept = merged.get(chunk.chunk_id)
            if kept is None:
                merged[chunk.chunk_id] = chunk.copy()
                continue
            # Same chunk seen by another retriever: keep every score it earned.
            for attr in ("vector_score", "vector_rank", "keyword_score", "keyword_rank", "rerank_score"):
                if getattr(kept, attr) is None and getattr(chunk, attr) is not None:
                    setattr(kept, attr, getattr(chunk, attr))
    for chunk_id, score in scores.items():
        merged[chunk_id].rrf_score = score
    fused = sorted(merged.values(), key=lambda c: (-c.rrf_score, c.chunk_id))
    return fused[:top_k] if top_k else fused
