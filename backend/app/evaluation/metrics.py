"""Evaluation metrics. Pure functions over ranked relevance judgements.

Relevance is binary and judged from the dataset's gold evidence: a retrieved
chunk is relevant when it comes from the named document and contains the
gold snippet.
"""
from __future__ import annotations

import math
import re

from app.core.text import normalize_for_match


def chunk_matches(chunk: dict, evidence: dict) -> bool:
    if chunk.get("document_name") != evidence["document"]:
        return False
    return normalize_for_match(evidence["contains"]) in normalize_for_match(chunk.get("content", ""))


def relevance_flags(chunks: list[dict], evidence: list[dict]) -> list[bool]:
    return [any(chunk_matches(c, e) for e in evidence) for c in chunks]


def evidence_found(chunks: list[dict], evidence: list[dict]) -> list[bool]:
    return [any(chunk_matches(c, e) for c in chunks) for e in evidence]


def recall_at_k(chunks: list[dict], evidence: list[dict], k: int) -> float:
    """Share of gold evidence items present in the top k."""
    if not evidence:
        return 0.0
    found = evidence_found(chunks[:k], evidence)
    return sum(found) / len(evidence)


def precision_at_k(chunks: list[dict], evidence: list[dict], k: int) -> float:
    """Share of the top k that is relevant. Divides by k (not by the number
    returned), so returning fewer than k chunks is not rewarded."""
    if k <= 0:
        return 0.0
    return sum(relevance_flags(chunks[:k], evidence)) / k


def reciprocal_rank(chunks: list[dict], evidence: list[dict]) -> float:
    for rank, relevant in enumerate(relevance_flags(chunks, evidence), start=1):
        if relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(chunks: list[dict], evidence: list[dict], k: int) -> float:
    flags = relevance_flags(chunks[:k], evidence)
    dcg = sum(1.0 / math.log2(rank + 1) for rank, rel in enumerate(flags, start=1) if rel)
    ideal_hits = min(k, max(len(evidence), sum(flags)))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def context_precision(chunks: list[dict], evidence: list[dict]) -> float:
    """Rank-aware precision of the context given to the LLM (average precision):
    high when the relevant chunks come first."""
    flags = relevance_flags(chunks, evidence)
    hits, total = 0, 0.0
    for rank, relevant in enumerate(flags, start=1):
        if relevant:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


def context_recall(chunks: list[dict], evidence: list[dict]) -> float:
    return recall_at_k(chunks, evidence, len(chunks))


def answer_correctness(answer: str, expected_facts: list[str]) -> float:
    """Share of the expected facts (short strings) that appear in the answer."""
    if not expected_facts:
        return 0.0
    def canon(value: str) -> str:  # "$14,250" and "14250" must compare equal
        return normalize_for_match(re.sub(r"(?<=\d),(?=\d)", "", value))

    text = canon(answer)
    return sum(canon(f) in text for f in expected_facts) / len(expected_facts)


def citation_accuracy(citations: list[dict], evidence: list[dict]) -> float | None:
    """Share of the answer's citations that point at a gold evidence chunk.
    None when the answer has no citations."""
    if not citations:
        return None
    good = sum(
        any(c.get("document_name") == e["document"]
            and normalize_for_match(e["contains"]) in normalize_for_match(c.get("content", ""))
            for e in evidence)
        for c in citations)
    return good / len(citations)


def mean(values: list[float | None]) -> float | None:
    numbers = [v for v in values if v is not None]
    return round(sum(numbers) / len(numbers), 4) if numbers else None
