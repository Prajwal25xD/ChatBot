"""Cross-encoder reranking. Scores each (query, chunk) pair jointly, which is
slower but far more accurate than the bi-encoder used for first-stage recall."""
from __future__ import annotations

import threading
import time
from functools import lru_cache

import numpy as np

from app.core.config import Settings, get_settings
from app.core.logging import get_logger, log_event
from app.embeddings.service import resolve_device
from app.retrieval.types import RetrievedChunk

logger = get_logger(__name__)


class Reranker:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(
                        self.settings.reranker_model, max_length=512,
                        device=resolve_device(self.settings.device),
                        cache_folder=self.settings.model_cache_dir,
                    )
                    log_event(logger, "reranker_loaded", model=self.settings.reranker_model)
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance probability in [0, 1] for each text."""
        if not texts:
            return []
        raw = np.asarray(
            self._load().predict([(query, t) for t in texts], batch_size=16, show_progress_bar=False),
            dtype=np.float64,
        ).reshape(-1)
        # Some library versions return logits, others probabilities.
        if raw.min() < 0.0 or raw.max() > 1.0:
            raw = 1.0 / (1.0 + np.exp(-raw))
        return [float(x) for x in raw]

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int,
               threshold: float = 0.0) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Returns (all candidates sorted by score, the top_k that clear `threshold`)."""
        started = time.perf_counter()
        texts = [
            f"{c.section_heading}\n{c.content}" if c.section_heading else c.content for c in chunks
        ]
        for chunk, score in zip(chunks, self.score(query, texts)):
            chunk.rerank_score = score
        ranked = sorted(chunks, key=lambda c: (-(c.rerank_score or 0.0), c.chunk_id))
        selected = [c for c in ranked if (c.rerank_score or 0.0) >= threshold][:top_k]
        log_event(
            logger, "reranked", candidates=len(chunks), selected=len(selected),
            rerank_ms=round((time.perf_counter() - started) * 1000),
        )
        return ranked, selected


@lru_cache
def get_reranker() -> Reranker:
    return Reranker()
