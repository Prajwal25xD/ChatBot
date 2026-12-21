"""Embedding service. Knows nothing about retrieval or the database: it turns
text into vectors and describes the model that produced them."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from app.core.config import Settings, get_settings
from app.core.logging import get_logger, log_event

logger = get_logger(__name__)


@dataclass(frozen=True)
class EmbeddingModelInfo:
    name: str
    version: str
    dimension: int
    normalized: bool


class EmbeddingDimensionError(RuntimeError):
    pass


def resolve_device(setting: str) -> str:
    if setting != "auto":
        return setting
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class EmbeddingService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model = None
        self._lock = threading.Lock()

    @property
    def info(self) -> EmbeddingModelInfo:
        s = self.settings
        return EmbeddingModelInfo(
            s.embedding_model, s.embedding_model_version, s.embedding_dimension, s.embedding_normalize
        )

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    started = time.perf_counter()
                    model = SentenceTransformer(
                        self.settings.embedding_model,
                        cache_folder=self.settings.model_cache_dir,
                        device=resolve_device(self.settings.device),
                    )
                    dimension_of = getattr(model, "get_embedding_dimension", None) or \
                        model.get_sentence_embedding_dimension
                    actual = dimension_of()
                    if actual != self.settings.embedding_dimension:
                        raise EmbeddingDimensionError(
                            f"{self.settings.embedding_model} produces {actual}-d vectors but "
                            f"EMBEDDING_DIMENSION={self.settings.embedding_dimension}. "
                            "Set EMBEDDING_DIMENSION to match the model."
                        )
                    self._model = model
                    log_event(
                        logger, "embedding_model_loaded", model=self.settings.embedding_model,
                        dimension=actual, load_ms=round((time.perf_counter() - started) * 1000),
                    )
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.settings.embedding_dimension), dtype=np.float32)
        vectors = self._load().encode(
            texts,
            batch_size=self.settings.embedding_batch_size,
            normalize_embeddings=self.settings.embedding_normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Batch-embeds passages. Returns an (n, dimension) float32 array."""
        started = time.perf_counter()
        vectors = self._encode(texts)
        log_event(
            logger, "embeddings_generated", count=len(texts),
            embed_ms=round((time.perf_counter() - started) * 1000),
        )
        return vectors

    def embed_query(self, text: str) -> np.ndarray:
        """Embeds a query with the same model (plus the model's query prefix)."""
        return self._encode([self.settings.embedding_query_prefix + text])[0]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Symmetric embedding (no query prefix), e.g. for sentence-to-sentence similarity."""
        return self._encode(texts)


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0
