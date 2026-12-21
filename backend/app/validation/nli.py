"""Natural-language-inference model used as the independent fact checker.

It is a different model from the answer generator, trained for a different
task (does premise P entail / contradict hypothesis H?), and it sees only the
evidence text and one claim - never the generator's prompt or its opinion of
its own answer.
"""
from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np

from app.core.config import Settings, get_settings
from app.core.logging import get_logger, log_event
from app.embeddings.service import resolve_device

logger = get_logger(__name__)


class NLIVerifier:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model = None
        self._labels: dict[str, int] = {}
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    model = CrossEncoder(
                        self.settings.nli_model, max_length=384,
                        device=resolve_device(self.settings.device),
                        cache_folder=self.settings.model_cache_dir,
                    )
                    id2label = model.model.config.id2label
                    self._labels = {str(label).lower(): int(i) for i, label in id2label.items()}
                    if not {"entailment", "contradiction"} <= set(self._labels):
                        raise RuntimeError(
                            f"{self.settings.nli_model} is not an NLI model (labels: {id2label})")
                    self._model = model
                    log_event(logger, "nli_model_loaded", model=self.settings.nli_model)
        return self._model

    def score(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        """For each (premise, hypothesis): (P(entailment), P(contradiction))."""
        if not pairs:
            return []
        model = self._load()
        logits = np.asarray(model.predict(pairs, batch_size=16, show_progress_bar=False),
                            dtype=np.float64).reshape(len(pairs), -1)
        if logits.min() >= 0.0 and np.allclose(logits.sum(axis=1), 1.0, atol=1e-3):
            probs = logits  # this library version already applied softmax
        else:
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = exp / exp.sum(axis=1, keepdims=True)
        e, c = self._labels["entailment"], self._labels["contradiction"]
        return [(float(p[e]), float(p[c])) for p in probs]


@lru_cache
def get_nli() -> NLIVerifier:
    return NLIVerifier()
