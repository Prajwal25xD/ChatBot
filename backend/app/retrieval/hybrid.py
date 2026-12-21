"""Hybrid retrieval: vector + keyword in parallel -> RRF -> cross-encoder rerank,
with a quality check and adaptive retries when the evidence looks weak."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

from app.core.config import Settings, get_settings
from app.core.logging import Timings, get_logger, log_event
from app.database import documents_repo
from app.database.connection import get_conn
from app.embeddings.service import EmbeddingService, get_embedding_service
from app.reranking.reranker import Reranker, get_reranker
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.keyword import KeywordRetriever
from app.retrieval.types import RetrievalAttempt, RetrievalResult, RetrievedChunk
from app.retrieval.vector import VectorRetriever

logger = get_logger(__name__)
_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="retrieval")


@dataclass
class RetrievalOptions:
    vector_top_k: int
    keyword_top_k: int
    fusion_top_k: int
    final_top_k: int
    similarity_threshold: float
    rerank_threshold: float
    vector_weight: float
    keyword_weight: float
    mode: str = "hybrid"  # hybrid | vector | keyword
    adaptive: bool = True
    document_ids: list[str] | None = None

    @classmethod
    def from_settings(cls, s: Settings, **overrides) -> "RetrievalOptions":
        base = dict(
            vector_top_k=s.vector_top_k, keyword_top_k=s.keyword_top_k,
            fusion_top_k=s.fusion_top_k, final_top_k=s.final_top_k,
            similarity_threshold=s.similarity_threshold, rerank_threshold=s.rerank_threshold,
            vector_weight=s.rrf_vector_weight, keyword_weight=s.rrf_keyword_weight,
        )
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base)


class HybridRetriever:
    def __init__(self, settings: Settings | None = None, embedder: EmbeddingService | None = None,
                 reranker: Reranker | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedding_service()
        self.reranker = reranker or get_reranker()
        self.keyword = KeywordRetriever()
        self._vector: VectorRetriever | None = None

    @property
    def vector(self) -> VectorRetriever:
        if self._vector is None:
            with get_conn() as conn:
                model_id = documents_repo.get_or_create_embedding_model(conn, self.embedder.info)
            self._vector = VectorRetriever(model_id, self.embedder.info.dimension)
        return self._vector

    # ----------------------------------------------------------- single pass
    def _attempt(self, query: str, user: str, opts: RetrievalOptions, strategy: str,
                 timings: Timings, rerank_query: str | None = None) -> RetrievalAttempt:
        def run_vector() -> list[RetrievedChunk]:
            if opts.mode == "keyword":
                return []
            embedding = self.embedder.embed_query(query)
            return self.vector.search(
                embedding, user, opts.vector_top_k, opts.similarity_threshold, opts.document_ids
            )

        def run_keyword() -> list[RetrievedChunk]:
            if opts.mode == "vector":
                return []
            return self.keyword.search(query, user, opts.keyword_top_k, opts.document_ids)

        with timings.measure("search_ms"):
            vector_future = _executor.submit(run_vector)
            keyword_future = _executor.submit(run_keyword)
            vector_hits, keyword_hits = vector_future.result(), keyword_future.result()

        fused = reciprocal_rank_fusion(
            [(vector_hits, opts.vector_weight), (keyword_hits, opts.keyword_weight)],
            k=self.settings.rrf_k, top_k=opts.fusion_top_k,
        )
        with timings.measure("rerank_ms"):
            reranked, final = self.reranker.rerank(
                rerank_query or query, fused, opts.final_top_k, opts.rerank_threshold
            )
        top = final[0].rerank_score if final else 0.0
        return RetrievalAttempt(
            strategy=strategy, query=query, vector=vector_hits, keyword=keyword_hits, fused=fused,
            reranked=reranked, final=final, top_score=top or 0.0,
            sufficient=bool(final) and (top or 0.0) >= self.settings.retrieval_min_top_score,
        )

    # -------------------------------------------------------------- adaptive
    def retrieve(self, query: str, user: str, opts: RetrievalOptions | None = None,
                 expand: Callable[[str], list[str]] | None = None) -> RetrievalResult:
        """Retrieves evidence for `query`.

        If the first pass is weak (nothing clears the rerank threshold, or the
        best chunk scores below RETRIEVAL_MIN_TOP_SCORE) further strategies run,
        up to ADAPTIVE_MAX_RETRIES:
          1. expanded_query - alternative phrasings from `expand` (an LLM rewrite),
             fused together with the original query's candidates
          2. wider_net      - double every top-k and drop the similarity floor
        The best attempt (highest top rerank score) wins. Candidates are always
        reranked against the original `query`, so a bad rewrite cannot make
        irrelevant text look relevant.
        """
        opts = opts or RetrievalOptions.from_settings(self.settings)
        timings = Timings()
        attempts = [self._attempt(query, user, opts, "initial", timings)]

        if opts.adaptive and not attempts[0].sufficient:
            strategies: list[str] = (["expanded_query"] if expand else []) + ["wider_net"]
            for strategy in strategies[: self.settings.adaptive_max_retries]:
                if strategy == "expanded_query":
                    with timings.measure("expand_ms"):
                        alternatives = [a for a in (expand(query) if expand else []) if a and a != query]
                    if not alternatives:
                        continue
                    attempt = self._multi_query(query, alternatives[:3], user, opts, timings)
                else:
                    wide = RetrievalOptions(**{
                        **opts.__dict__, "vector_top_k": opts.vector_top_k * 2,
                        "keyword_top_k": opts.keyword_top_k * 2,
                        "fusion_top_k": opts.fusion_top_k * 2, "similarity_threshold": 0.0,
                    })
                    attempt = self._attempt(query, user, wide, "wider_net", timings)
                attempts.append(attempt)
                if attempt.sufficient:
                    break

        best = max(attempts, key=lambda a: (a.sufficient, a.top_score))
        log_event(
            logger, "retrieval_completed", attempts=len(attempts), strategy=best.strategy,
            vector_count=len(best.vector), keyword_count=len(best.keyword),
            fused_count=len(best.fused), final_count=len(best.final),
            top_score=round(best.top_score, 4), sufficient=best.sufficient, **timings,
        )
        return RetrievalResult(query=query, attempts=attempts, best=best, timings_ms=dict(timings))

    def _multi_query(self, query: str, alternatives: list[str], user: str,
                     opts: RetrievalOptions, timings: Timings) -> RetrievalAttempt:
        """Searches several phrasings, fuses all candidate lists, reranks against `query`."""
        vector_lists, keyword_lists = [], []
        with timings.measure("search_ms"):
            for q in [query, *alternatives]:
                if opts.mode != "keyword":
                    vector_lists.append(self.vector.search(
                        self.embedder.embed_query(q), user, opts.vector_top_k,
                        opts.similarity_threshold, opts.document_ids))
                if opts.mode != "vector":
                    keyword_lists.append(self.keyword.search(
                        q, user, opts.keyword_top_k, opts.document_ids))
        fused = reciprocal_rank_fusion(
            [(hits, opts.vector_weight) for hits in vector_lists]
            + [(hits, opts.keyword_weight) for hits in keyword_lists],
            k=self.settings.rrf_k, top_k=opts.fusion_top_k,
        )
        with timings.measure("rerank_ms"):
            reranked, final = self.reranker.rerank(query, fused, opts.final_top_k, opts.rerank_threshold)
        top = final[0].rerank_score if final else 0.0
        return RetrievalAttempt(
            strategy="expanded_query", query=" | ".join([query, *alternatives]),
            vector=[c for hits in vector_lists for c in hits],
            keyword=[c for hits in keyword_lists for c in hits],
            fused=fused, reranked=reranked, final=final, top_score=top or 0.0,
            sufficient=bool(final) and (top or 0.0) >= self.settings.retrieval_min_top_score,
        )


def merge_results(results: list[RetrievalResult], final_top_k: int) -> list[RetrievedChunk]:
    """Combines evidence retrieved for several sub-queries.

    Round-robin by rank so each sub-query is represented, de-duplicated by
    chunk, keeping the best rerank score a chunk earned for any sub-query.
    """
    best: dict[str, RetrievedChunk] = {}
    order: list[str] = []
    depth = max((len(r.final) for r in results), default=0)
    for rank in range(depth):
        for result in results:
            if rank >= len(result.final):
                continue
            chunk = result.final[rank]
            kept = best.get(chunk.chunk_id)
            if kept is None:
                best[chunk.chunk_id] = chunk.copy()
                order.append(chunk.chunk_id)
            elif (chunk.rerank_score or 0) > (kept.rerank_score or 0):
                kept.rerank_score = chunk.rerank_score
    limit = max(final_top_k, min(len(order), len(results) * 2))
    return [best[cid] for cid in order[:limit]]
