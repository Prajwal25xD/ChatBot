from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_name: str
    doc_type: str
    version_number: int
    version_created_at: str
    chunk_index: int
    content: str
    page_number: int | None = None
    section_heading: str | None = None
    # Scores are filled in as the chunk moves through the pipeline.
    vector_score: float | None = None  # cosine similarity
    vector_rank: int | None = None
    keyword_score: float | None = None  # ts_rank_cd
    keyword_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None  # cross-encoder probability, 0..1
    # Text actually sent to the LLM (after contextual compression).
    context_text: str | None = None

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "RetrievedChunk":
        return cls(
            chunk_id=str(row["id"]),
            document_id=str(row["document_id"]),
            document_name=row["filename"],
            doc_type=row["doc_type"],
            version_number=row["version_number"],
            version_created_at=row["version_created_at"].isoformat(),
            chunk_index=row["chunk_index"],
            content=row["content"],
            page_number=row["page_number"],
            section_heading=row["section_heading"],
        )

    def copy(self) -> "RetrievedChunk":
        return RetrievedChunk(**asdict(self))

    def scores(self) -> dict[str, Any]:
        """Identity + scores only (no text): safe for logs."""
        return {
            "chunk_id": self.chunk_id, "document_id": self.document_id,
            "page_number": self.page_number, "vector_score": _r(self.vector_score),
            "vector_rank": self.vector_rank, "keyword_score": _r(self.keyword_score),
            "keyword_rank": self.keyword_rank, "rrf_score": _r(self.rrf_score, 5),
            "rerank_score": _r(self.rerank_score),
        }

    def to_dict(self, max_chars: int | None = None) -> dict[str, Any]:
        data = asdict(self)
        for key in ("vector_score", "keyword_score", "rerank_score"):
            data[key] = _r(data[key])
        data["rrf_score"] = _r(data["rrf_score"], 5)
        if max_chars and len(data["content"]) > max_chars:
            data["content"] = data["content"][:max_chars].rstrip() + "…"
        return data


def _r(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


@dataclass
class RetrievalAttempt:
    strategy: str
    query: str
    vector: list[RetrievedChunk]
    keyword: list[RetrievedChunk]
    fused: list[RetrievedChunk]
    reranked: list[RetrievedChunk]
    final: list[RetrievedChunk]
    top_score: float
    sufficient: bool

    def summary(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy, "query": self.query, "vector_count": len(self.vector),
            "keyword_count": len(self.keyword), "fused_count": len(self.fused),
            "final_count": len(self.final), "top_score": _r(self.top_score),
            "sufficient": self.sufficient,
        }


@dataclass
class RetrievalResult:
    query: str
    attempts: list[RetrievalAttempt]
    best: RetrievalAttempt
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def final(self) -> list[RetrievedChunk]:
        return self.best.final

    @property
    def sufficient(self) -> bool:
        return self.best.sufficient
