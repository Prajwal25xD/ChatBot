"""Confidence score computed from measured evidence - never from what the LLM
says about its own certainty.

It is a weighted heuristic over four observable signals, useful for ranking
answers and for warning users. It is not a calibrated probability.
"""
from __future__ import annotations

from app.retrieval.types import RetrievedChunk
from app.validation.validator import ValidationReport

WEIGHTS = {"retrieval_relevance": 0.25, "evidence_coverage": 0.35,
           "claim_verification": 0.20, "citation_accuracy": 0.20}


def compute_confidence(report: ValidationReport, chunks: list[RetrievedChunk]) -> dict:
    if report.abstained or not chunks:
        return {"score": None, "label": "not_applicable", "components": {}, "caps": []}

    top = sorted((c.rerank_score or 0.0 for c in chunks), reverse=True)[:3]
    factual = [c for c in report.claims if c.is_factual]
    supported = [c for c in factual if c.verdict == "supported"]
    # NLI-entailed claims count at their entailment probability; claims accepted
    # only by lexical match count for less.
    strengths = [c.entailment if c.method == "nli" else 0.6 for c in supported]
    components = {
        "retrieval_relevance": sum(top) / len(top) if top else 0.0,
        "evidence_coverage": len(supported) / len(factual) if factual else 0.0,
        "claim_verification": sum(strengths) / len(factual) if factual else 0.0,
        "citation_accuracy": (sum(1 for c in factual if c.citation_status == "correct") / len(factual)
                              if factual else 0.0),
    }
    score = sum(WEIGHTS[name] * value for name, value in components.items())

    caps = []
    if not report.passed:
        score = min(score, 0.30)
        caps.append("validation failed: capped at 0.30")
    if report.conflicts:
        score = min(score, 0.60)
        caps.append("source documents conflict: capped at 0.60")
    if any(e.type == "missing_information" for e in report.errors):
        score = min(score, 0.75)
        caps.append("answer may be incomplete: capped at 0.75")

    label = "high" if score >= 0.75 else "medium" if score >= 0.5 else "low"
    return {"score": round(score, 3), "label": label,
            "components": {k: round(v, 3) for k, v in components.items()}, "caps": caps}
