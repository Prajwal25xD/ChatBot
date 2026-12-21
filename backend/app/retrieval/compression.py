"""Contextual compression: trim each retrieved chunk to the sentences that
matter for the question before it is sent to the LLM.

Extractive only - sentences are kept verbatim or dropped, never rewritten -
so compression cannot introduce text that is not in the source. The validator
still checks claims against the full, uncompressed chunks.
"""
from __future__ import annotations

import numpy as np

from app.core.config import Settings, get_settings
from app.core.text import content_words, split_sentences, word_count
from app.embeddings.service import EmbeddingService, get_embedding_service
from app.retrieval.types import RetrievedChunk


class ContextCompressor:
    def __init__(self, settings: Settings | None = None,
                 embedder: EmbeddingService | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedding_service()

    def compress(self, query: str, chunks: list[RetrievedChunk]) -> dict:
        """Sets `context_text` on every chunk. Returns word counts before/after."""
        s = self.settings
        before = after = 0
        query_terms = set(content_words(query))
        query_vec = self.embedder.embed_query(query) if s.compression_enabled else None
        for chunk in chunks:
            words_in = word_count(chunk.content)
            before += words_in
            is_table = "\n" in chunk.content and "; " in chunk.content
            units = chunk.content.split("\n") if is_table else split_sentences(chunk.content)
            if not s.compression_enabled or words_in < s.compression_min_words or len(units) < 4:
                chunk.context_text = chunk.content
                after += words_in
                continue

            vectors = self.embedder.embed_texts(units)
            similarity = vectors @ query_vec  # embeddings are L2-normalised
            keep_n = max(2, int(np.ceil(len(units) * s.compression_keep_ratio)))
            keep = set(np.argsort(-similarity)[:keep_n].tolist())
            # Always keep sentences that share a content word with the query, and
            # the neighbours of the best sentence (answers often span two sentences).
            keep |= {i for i, u in enumerate(units) if query_terms & set(content_words(u))}
            best = int(np.argmax(similarity))
            keep |= {i for i in (best - 1, best + 1) if 0 <= i < len(units)}

            parts: list[str] = []
            previous = -1
            for i in sorted(keep):
                if parts and i != previous + 1 and not is_table:
                    parts.append("[...]")
                parts.append(units[i])
                previous = i
            chunk.context_text = ("\n" if is_table else " ").join(parts)
            after += word_count(chunk.context_text)
        return {"words_before": before, "words_after": after}
