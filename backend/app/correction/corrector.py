"""Automatic correction loop: validate -> fix -> revalidate.

Fix strategies, cheapest first:
  * citation_repair       deterministic: point each supported claim at the
                          source the validator found for it (no LLM call)
  * additional_retrieval  fetch more evidence for claims that lacked support
  * llm_revision          ask the generator to rewrite, given the exact claims
                          that failed and why

Every corrected answer goes back through the same validator. If it still
fails after MAX_CORRECTION_ATTEMPTS, the user gets a transparent
insufficient-evidence response containing only verified statements.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from app.core.config import Settings, get_settings
from app.core.logging import get_logger, log_event
from app.generation.generator import NOT_FOUND, AnswerGenerator
from app.retrieval.types import RetrievedChunk
from app.validation.claims import CITATION, extract_claims
from app.validation.validator import AnswerValidator, ValidationReport

logger = get_logger(__name__)
NEEDS_EVIDENCE = {"hallucination", "unsupported_assumption", "incorrect_numerical_values",
                  "incorrect_factual_statement", "missing_information"}
MAX_EXTRA_CHUNKS = 3


@dataclass
class Attempt:
    attempt: int  # 0 = the original answer
    answer: str
    report: ValidationReport
    actions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"attempt": self.attempt, "answer": self.answer, "actions": self.actions,
                "passed": self.report.passed, "scores": self.report.scores,
                "validation_ms": self.report.validation_ms,
                "errors": [e.__dict__ for e in self.report.errors]}


@dataclass
class CorrectionOutcome:
    answer: str
    status: str  # verified | corrected | insufficient_evidence
    report: ValidationReport
    attempts: list[Attempt]
    chunks: list[RetrievedChunk]  # may have grown through additional retrieval
    llm_ms: int = 0

    @property
    def correction_attempts(self) -> int:
        return len(self.attempts) - 1


def repair_citations(answer: str, report: ValidationReport) -> str:
    """Rewrites citation markers of supported claims to the sources that support them."""
    claims = {c.index: c for c in extract_claims(answer)}
    for verdict in report.claims:
        if verdict.citation_status not in ("missing", "wrong", "invalid"):
            continue
        claim = claims.get(verdict.index)
        if claim is None or not verdict.supporting_sources:
            continue
        keep = [c for c in claim.citations if c in verdict.supporting_sources]
        markers = "".join(f"[{n}]" for n in (keep or [verdict.best_source]))
        body = re.sub(r"\s+([.,;:!?])", r"\1", CITATION.sub("", claim.raw)).rstrip()
        ending = body[-1] if body and body[-1] in ".!?" else ""
        fixed = f"{body[:-1] if ending else body} {markers}{ending or '.'}"
        if claim.raw in answer:
            answer = answer.replace(claim.raw, fixed, 1)
        else:  # the sentence was normalised during extraction; fall back to its text
            answer = answer.replace(claim.text, fixed, 1) if claim.text in answer else answer
    return answer


def insufficient_evidence_answer(report: ValidationReport) -> str:
    supported = [c for c in report.claims
                 if c.is_factual and c.verdict == "supported" and c.best_source]
    message = ("I could not produce an answer that is fully supported by the provided documents, "
               "so I am not presenting one.")
    if supported:
        lines = "\n".join(f"- {c.text.rstrip('.')} [{c.best_source}]." for c in supported)
        message += f"\n\nWhat the documents do support:\n{lines}"
    return message


class AnswerCorrector:
    def __init__(self, generator: AnswerGenerator, validator: AnswerValidator,
                 settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.generator = generator
        self.validator = validator

    def run(self, question: str, answer: str, chunks: list[RetrievedChunk], *,
            history: list[dict] | None = None, search_query: str | None = None,
            retrieve_more: Callable[[str], list[RetrievedChunk]] | None = None) -> CorrectionOutcome:
        chunks = list(chunks)
        report = self.validator.validate(question, answer, chunks)
        attempts = [Attempt(0, answer, report)]
        llm_ms = 0
        warning_retry_used = False

        while len(attempts) - 1 < self.settings.max_correction_attempts:
            if report.abstained:
                break
            if report.passed:
                # Warnings (e.g. possibly incomplete) earn one improvement attempt.
                if not (self.settings.improve_on_warnings and report.warnings) or warning_retry_used:
                    break
                warning_retry_used = True

            actions: list[str] = []
            kinds = {e.type for e in report.errors}
            if kinds == {"incorrect_citation"}:
                candidate = repair_citations(answer, report)
                if candidate != answer:
                    actions.append("citation_repair")
            if not actions:
                if retrieve_more and kinds & NEEDS_EVIDENCE:
                    added = self._more_evidence(report, chunks, retrieve_more)
                    if added:
                        actions.append(f"additional_retrieval(+{added})")
                problems = [e.message for e in report.errors]
                result = self.generator.revise(question, chunks, answer, problems, history, search_query)
                llm_ms += result.llm_ms
                candidate = result.answer
                actions.append("llm_revision")

            candidate_report = self.validator.validate(question, candidate, chunks)
            # A citation-only failure after a rewrite is fixed in place, same attempt.
            if (not candidate_report.passed and not candidate_report.abstained
                    and {e.type for e in candidate_report.blocking} == {"incorrect_citation"}):
                repaired = repair_citations(candidate, candidate_report)
                if repaired != candidate:
                    candidate, candidate_report = repaired, self.validator.validate(
                        question, repaired, chunks, check_completeness=False)
                    actions.append("citation_repair")

            attempts.append(Attempt(len(attempts), candidate, candidate_report, actions))
            # Never trade a passing answer for a failing rewrite.
            if report.passed and not candidate_report.passed:
                break
            answer, report = candidate, candidate_report

        changed = len(attempts) > 1 and answer != attempts[0].answer
        # "corrected" means the first draft FAILED validation and a later one passed.
        corrected = changed and not attempts[0].report.passed
        if report.abstained:
            status, final = "insufficient_evidence", (NOT_FOUND if changed else answer)
        elif report.passed:
            status, final = ("corrected" if corrected else "verified"), answer
        else:
            status, final = "insufficient_evidence", insufficient_evidence_answer(report)
            log_event(logger, "validation_failed_after_correction",
                      attempts=len(attempts) - 1, errors=[e.type for e in report.blocking])
        log_event(logger, "correction_finished", status=status,
                  correction_attempts=len(attempts) - 1)
        return CorrectionOutcome(final, status, report, attempts, chunks, llm_ms)

    @staticmethod
    def _more_evidence(report: ValidationReport, chunks: list[RetrievedChunk],
                       retrieve_more: Callable[[str], list[RetrievedChunk]]) -> int:
        """Searches for evidence about each failed claim; appends unseen chunks."""
        seen = {c.chunk_id for c in chunks}
        added = 0
        for error in report.errors:
            if error.type not in NEEDS_EVIDENCE or not error.claim or added >= MAX_EXTRA_CHUNKS:
                continue
            for chunk in retrieve_more(error.claim)[:2]:
                if chunk.chunk_id not in seen and added < MAX_EXTRA_CHUNKS:
                    chunk.context_text = chunk.content
                    chunks.append(chunk)
                    seen.add(chunk.chunk_id)
                    added += 1
        return added
