"""Independent answer validation.

The generator is never asked whether its answer is right. Instead:

  1. Claim extraction   - deterministic sentence-level split (claims.py)
  2. Evidence check     - each claim vs. evidence windows from every retrieved
                          chunk, scored by a separate NLI model (nli.py), plus
                          deterministic number matching and lexical coverage
  3. Citation check     - does the cited source actually support the claim?
  4. Conflict check     - is a supported claim contradicted by another document?
  5. Relevance check    - embedding similarity of question and answer, or the
                          cross-encoder relevance of the evidence the answer rests on
  6. Completeness check - optional LLM judge whose findings only count when the
                          quote it gives is found verbatim in the cited source

Errors are classified into the eight types in `ERROR_TYPES`.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from app.core.config import Settings, get_settings
from app.core.logging import get_logger, log_event
from app.core.text import (content_words, extract_numbers, normalize_for_match, split_sentences,
                           truncate)
from app.embeddings.service import EmbeddingService, get_embedding_service
from app.generation.generator import is_abstention
from app.generation.llm import LLMClient, LLMError, chat_json
from app.reranking.reranker import Reranker, get_reranker
from app.retrieval.types import RetrievedChunk
from app.validation.claims import Claim, extract_claims, strip_citations
from app.validation.nli import NLIVerifier, get_nli

logger = get_logger(__name__)

ERROR_TYPES = (
    "hallucination", "incorrect_factual_statement", "missing_information",
    "contradictory_information", "irrelevant_response", "incorrect_numerical_values",
    "unsupported_assumption", "incorrect_citation",
)
_DISCLOSURE = re.compile(
    r"conflict|disagree|differ|inconsisten|however|whereas|while the|in contrast|supersed|"
    r"replac|earlier|previous|older|newer|updated|more recent|on the other hand", re.I)
MAX_NLI_WINDOWS_PER_CLAIM = 8
# An answer whose evidence is this relevant to the question is on-topic even
# when the answer itself is terse ("March 31.").
EVIDENCE_RELEVANCE_FLOOR = 0.30


@dataclass
class ClaimVerdict:
    index: int
    text: str
    citations: list[int]
    is_factual: bool
    verdict: str = "not_checked"  # supported | contradicted | unsupported | not_checked
    method: str | None = None  # nli | lexical
    entailment: float = 0.0
    contradiction: float = 0.0
    lexical_overlap: float = 0.0
    supporting_sources: list[int] = field(default_factory=list)  # 1-based source numbers
    best_source: int | None = None
    evidence: str | None = None  # the window that decided the verdict
    citation_status: str = "n/a"  # correct | missing | wrong | invalid | n/a
    numbers_not_in_evidence: list[str] = field(default_factory=list)


@dataclass
class ValidationIssue:
    type: str
    severity: str  # blocking | warning
    message: str
    claim_index: int | None = None
    claim: str | None = None
    source: int | None = None


@dataclass
class ValidationReport:
    passed: bool
    abstained: bool
    scores: dict
    claims: list[ClaimVerdict]
    errors: list[ValidationIssue]
    conflicts: list[dict]
    validation_ms: int = 0
    validator: dict = field(default_factory=dict)

    @property
    def blocking(self) -> list[ValidationIssue]:
        return [e for e in self.errors if e.severity == "blocking"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [e for e in self.errors if e.severity == "warning"]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Window:
    source: int  # 1-based
    text: str
    terms: frozenset[str]
    numbers: frozenset[str]
    is_row: bool = False


def _terms(text: str) -> set[str]:
    """Content words excluding bare numbers (numbers are compared separately)."""
    return {w for w in content_words(text) if not w.replace(".", "").replace("-", "").isdigit()}


_ANCHOR = re.compile(r"\b(?:[A-Z]{2,}[A-Za-z0-9]*(?:-[A-Za-z0-9]+)*|[A-Za-z]+-?\d+[A-Za-z0-9-]*|\d+[A-Za-z]+)\b")
_PROPER = re.compile(r"(?<=[a-z,;] )[A-Z][a-z]{2,}")


def _anchors(text: str, proper_nouns: bool = True) -> set[str]:
    """Identifiers and names a piece of evidence must share with a claim to be
    about the same thing: acronyms and codes (XL, MR-20, HX-200) and capitalised
    words that are not sentence-initial (Premium, Rotterdam)."""
    found = _ANCHOR.findall(text) + (_PROPER.findall(text) if proper_nouns else [])
    return _terms(" ".join(found))


def _windows(chunks: list[RetrievedChunk]) -> list[_Window]:
    """Evidence windows: every sentence (or table row) and every run of three
    sentences, each prefixed with its section heading for context."""
    out: list[_Window] = []
    for number, chunk in enumerate(chunks, start=1):
        # Words and numbers of the document name count as context too, so a claim
        # like "the 2023 policy says ..." can match remote_work_policy_2023.txt.
        name = re.sub(r"\.[A-Za-z0-9]+$", "", chunk.document_name).replace("_", " ")
        name_terms, name_numbers = _terms(name), extract_numbers(name) | {chunk.version_created_at[:4]}
        is_table = "\n" in chunk.content and "; " in chunk.content
        units = [u.strip() for u in
                 (chunk.content.split("\n") if is_table else split_sentences(chunk.content)) if u.strip()]
        spans = list(units)
        if not is_table:
            spans += [" ".join(units[i:i + 3]) for i in range(len(units) - 1)]
        for span in dict.fromkeys(spans):
            text = f"{chunk.section_heading}: {span}" if chunk.section_heading else span
            out.append(_Window(
                number, text, frozenset(_terms(text) | name_terms),
                frozenset(extract_numbers(text, include_words=True) | name_numbers), is_table))
    return out


class AnswerValidator:
    def __init__(self, nli: NLIVerifier | None = None, reranker: Reranker | None = None,
                 judge: LLMClient | None = None, settings: Settings | None = None,
                 embedder: EmbeddingService | None = None) -> None:
        self.settings = settings or get_settings()
        self.nli = nli or get_nli()
        self.reranker = reranker or get_reranker()
        self.embedder = embedder or get_embedding_service()
        self.judge = judge if self.settings.validator_llm_enabled else None

    # ------------------------------------------------------------------ public
    def validate(self, question: str, answer: str, chunks: list[RetrievedChunk],
                 check_completeness: bool = True, check_relevance: bool = True) -> ValidationReport:
        started = time.perf_counter()
        s = self.settings
        info = {"claim_checker": s.nli_model,
                "relevance_checker": f"{s.embedding_model} + {s.reranker_model}",
                "completeness_judge": getattr(self.judge, "model", None)}

        if is_abstention(answer):
            report = ValidationReport(
                passed=True, abstained=True, claims=[], errors=[], conflicts=[], validator=info,
                scores={"faithfulness": None, "citation_accuracy": None, "answer_relevance": None,
                        "completeness": None, "claims_total": 0, "claims_supported": 0})
            report.validation_ms = round((time.perf_counter() - started) * 1000)
            return report

        claims = extract_claims(answer)
        verdicts = self._verify_claims(claims, chunks)
        errors: list[ValidationIssue] = []
        self._claim_errors(verdicts, len(chunks), errors)
        conflicts = self._source_conflicts(verdicts, chunks, answer, errors)

        relevance, evidence_relevance = self._relevance(question, answer, verdicts)
        if check_relevance and relevance < s.answer_relevance_threshold and evidence_relevance < EVIDENCE_RELEVANCE_FLOOR:
            errors.append(ValidationIssue(
                "irrelevant_response", "blocking",
                f"The answer does not address the question (similarity {relevance:.2f}, "
                f"minimum {s.answer_relevance_threshold:.2f})."))

        missing = self._completeness(question, answer, chunks) if check_completeness else []
        for item in missing:
            errors.append(ValidationIssue(
                "missing_information", "warning",
                f"The question asks for this and source [{item['source']}] states it, but the "
                f"answer omits it: \"{truncate(item['quote'], 160)}\"", source=item["source"]))

        factual = [v for v in verdicts if v.is_factual]
        supported = [v for v in factual if v.verdict == "supported"]
        cited_ok = [v for v in factual if v.citation_status == "correct"]
        faithfulness = len(supported) / len(factual) if factual else 0.0
        if not factual:
            errors.append(ValidationIssue(
                "irrelevant_response", "blocking",
                "The answer contains no checkable factual statement."))
        elif faithfulness < s.min_supported_ratio and not any(
                e.severity == "blocking" and e.claim_index is not None for e in errors):
            errors.append(ValidationIssue(
                "unsupported_assumption", "blocking",
                f"Only {len(supported)} of {len(factual)} statements are supported by the sources."))

        report = ValidationReport(
            passed=not any(e.severity == "blocking" for e in errors),
            abstained=False, claims=verdicts, errors=errors, conflicts=conflicts, validator=info,
            scores={
                "faithfulness": round(faithfulness, 3),
                "citation_accuracy": round(len(cited_ok) / len(factual), 3) if factual else 0.0,
                "answer_relevance": round(relevance, 3),
                "evidence_relevance": round(evidence_relevance, 3),
                "completeness": None if not (check_completeness and self.judge) else (0.0 if missing else 1.0),
                "claims_total": len(factual), "claims_supported": len(supported),
            })
        report.validation_ms = round((time.perf_counter() - started) * 1000)
        log_event(logger, "answer_validated", passed=report.passed, claims=len(factual),
                  supported=len(supported), errors=[e.type for e in errors],
                  validation_ms=report.validation_ms)
        return report

    def _relevance(self, question: str, answer: str, verdicts: list[ClaimVerdict]) -> tuple[float, float]:
        """(question~answer embedding similarity, mean cross-encoder relevance of
        the evidence behind the supported claims)."""
        similarity = float(self.embedder.embed_query(question)
                           @ self.embedder.embed_texts([strip_citations(answer)])[0])
        evidence = [v.evidence for v in verdicts if v.verdict == "supported" and v.evidence]
        scores = self.reranker.score(question, evidence)
        return similarity, (max(scores) if scores else 0.0)

    # ------------------------------------------------------------ claim checks
    def _verify_claims(self, claims: list[Claim], chunks: list[RetrievedChunk]) -> list[ClaimVerdict]:
        s = self.settings
        windows = _windows(chunks)
        verdicts = [ClaimVerdict(c.index, c.text, c.citations, c.is_factual) for c in claims]

        # Choose, per claim, the windows worth sending to the NLI model: the most
        # lexically related ones overall, plus the best two from each cited source.
        jobs: list[tuple[int, int, float]] = []  # (claim position, window index, overlap)
        claim_terms: list[set[str]] = []
        for position, claim in enumerate(claims):
            terms = _terms(claim.text)
            claim_terms.append(terms)
            if not claim.is_factual or not windows:
                continue
            overlap = [len(terms & w.terms) / len(terms) if terms else 0.0 for w in windows]
            ranked = sorted(range(len(windows)), key=lambda i: -overlap[i])
            chosen = [i for i in ranked[:MAX_NLI_WINDOWS_PER_CLAIM] if overlap[i] > 0]
            for cited in claim.citations:
                chosen += [i for i in ranked if windows[i].source == cited][:2]
            jobs += [(position, i, overlap[i]) for i in dict.fromkeys(chosen)]

        scores = self.nli.score([(windows[i].text, claims[p].text) for p, i, _ in jobs])

        per_claim: dict[int, list[tuple[_Window, float, float, float]]] = {}
        for (position, i, overlap), (entail, contra) in zip(jobs, scores):
            per_claim.setdefault(position, []).append((windows[i], entail, contra, overlap))

        all_numbers = set().union(*(w.numbers for w in windows)) if windows else set()
        for position, verdict in enumerate(verdicts):
            if not verdict.is_factual:
                continue
            claim_numbers = extract_numbers(verdict.text)
            anchors = _anchors(verdict.text)
            strongest_contra = (0.0, 0.0, 0)  # (probability, overlap, source) of the best on-topic contradiction
            verdict.numbers_not_in_evidence = sorted(claim_numbers - all_numbers)
            evaluated = per_claim.get(position, [])
            best_support: tuple[float, _Window, str] | None = None
            for window, entail, contra, overlap in evaluated:
                verdict.lexical_overlap = max(verdict.lexical_overlap, overlap)
                same_subject = anchors <= window.terms
                # Evidence about a different entity (another table row, another
                # product) can neither contradict nor lexically support the claim.
                if contra > verdict.contradiction and overlap >= 0.3 and same_subject:
                    verdict.contradiction = contra
                    strongest_contra = (contra, overlap, window.source)
                    verdict.evidence, verdict.best_source = window.text, window.source
                verdict.entailment = max(verdict.entailment, entail)
                if not claim_numbers <= window.numbers:
                    continue  # a window that lacks the claim's numbers cannot support it
                method = None
                if entail >= s.nli_entail_threshold and (same_subject or not window.is_row):
                    method = "nli"
                elif overlap >= s.lexical_support_threshold and contra < 0.5 and same_subject:
                    method = "lexical"
                if method:
                    if window.source not in verdict.supporting_sources:
                        verdict.supporting_sources.append(window.source)
                    strength = entail if method == "nli" else overlap * 0.5
                    if best_support is None or strength > best_support[0]:
                        best_support = (strength, window, method)
            if best_support and best_support[2] == "lexical" and (
                    strongest_contra[0] >= s.nli_contradiction_threshold
                    and strongest_contra[1] >= best_support[0] * 2
                    and chunks[strongest_contra[2] - 1].document_id
                    == chunks[best_support[1].source - 1].document_id):
                # Word overlap does not outweigh an explicit contradiction in the same
                # document. (A contradiction from another document is a source
                # conflict and is reported separately.)
                best_support = None
            if best_support:
                _, window, method = best_support
                verdict.verdict, verdict.method = "supported", method
                verdict.evidence, verdict.best_source = window.text, window.source
            elif verdict.contradiction >= s.nli_contradiction_threshold:
                verdict.verdict = "contradicted"
            else:
                verdict.verdict = "unsupported"
            verdict.supporting_sources.sort()
            verdict.entailment = round(verdict.entailment, 3)
            verdict.contradiction = round(verdict.contradiction, 3)
            verdict.lexical_overlap = round(verdict.lexical_overlap, 3)
            verdict.evidence = truncate(verdict.evidence, 400) if verdict.evidence else None
        return verdicts

    def _claim_errors(self, verdicts: list[ClaimVerdict], source_count: int,
                      errors: list[ValidationIssue]) -> None:
        for v in verdicts:
            if not v.is_factual:
                continue
            quoted = f"\"{truncate(v.text, 200)}\""
            if v.verdict == "supported":
                invalid = [c for c in v.citations if not 1 <= c <= source_count]
                if not v.citations:
                    v.citation_status = "missing"
                    message = f"{quoted} has no citation; it is supported by source {_refs(v.supporting_sources)}."
                elif invalid:
                    v.citation_status = "invalid"
                    message = f"{quoted} cites source {_refs(invalid)}, which does not exist."
                elif not set(v.citations) <= set(v.supporting_sources):
                    v.citation_status = "wrong"
                    wrong = [c for c in v.citations if c not in v.supporting_sources]
                    message = (f"{quoted} cites source {_refs(wrong)}, which does not state this; "
                               f"it is supported by source {_refs(v.supporting_sources)}.")
                else:
                    v.citation_status = "correct"
                    continue
                errors.append(ValidationIssue("incorrect_citation", "blocking", message, v.index,
                                              v.text, v.best_source))
                continue

            v.citation_status = "n/a"
            if v.numbers_not_in_evidence:
                kind = "incorrect_numerical_values"
                reason = (f"the value {', '.join(v.numbers_not_in_evidence)} does not appear in "
                          "any source")
            elif v.verdict == "contradicted":
                kind = "incorrect_factual_statement"
                reason = f"source [{v.best_source}] says otherwise: \"{truncate(v.evidence or '', 200)}\""
            elif v.lexical_overlap < 0.4:
                kind = "hallucination"
                reason = "nothing in the sources states this"
            else:
                kind = "unsupported_assumption"
                reason = "the sources mention the topic but do not state this"
            errors.append(ValidationIssue(kind, "blocking", f"{quoted} - {reason}.", v.index,
                                          v.text, v.best_source))

    # --------------------------------------------------------- source conflicts
    def _source_conflicts(self, verdicts: list[ClaimVerdict], chunks: list[RetrievedChunk],
                          answer: str, errors: list[ValidationIssue]) -> list[dict]:
        """A claim one document supports and another document contradicts."""
        s = self.settings
        supported = [v for v in verdicts if v.is_factual and v.verdict == "supported"]
        if not supported:
            return []
        windows = [w for w in _windows(chunks)]
        conflicts: dict[frozenset, dict] = {}
        jobs = []
        for v in supported:
            home_docs = {chunks[n - 1].document_id for n in v.supporting_sources}
            # Codes and acronyms only: month or company names in the claim must not
            # hide a conflict with a document that words things differently.
            terms, anchors = _terms(v.text), _anchors(v.text, proper_nouns=False)
            for w in windows:
                if chunks[w.source - 1].document_id in home_docs or not terms:
                    continue
                if len(terms & w.terms) / len(terms) >= 0.5 and anchors <= w.terms:
                    jobs.append((v, w))
        for (v, w), (_, contra) in zip(jobs, self.nli.score([(w.text, v.text) for v, w in jobs])):
            if contra < s.nli_contradiction_threshold:
                continue
            a, b = chunks[v.best_source - 1], chunks[w.source - 1]
            key = frozenset((a.document_id, b.document_id))
            if key in conflicts and conflicts[key]["contradiction"] >= contra:
                continue
            newer = a if a.version_created_at >= b.version_created_at else b
            conflicts[key] = {
                "claim": v.text, "claim_index": v.index, "contradiction": round(contra, 3),
                "source_a": _source_ref(v.best_source, a, v.evidence),
                "source_b": _source_ref(w.source, b, w.text),
                "more_recent_upload": newer.document_name,
            }
        result = list(conflicts.values())
        for conflict in result:
            other_doc = chunks[conflict["source_b"]["source"] - 1].document_id
            both_sides_reported = any(
                other_doc in {chunks[n - 1].document_id for n in v.supporting_sources}
                for v in supported if v.index != conflict["claim_index"])
            conflict["disclosed_in_answer"] = both_sides_reported or bool(_DISCLOSURE.search(answer))
            if not conflict["disclosed_in_answer"]:
                errors.append(ValidationIssue(
                    "contradictory_information", "blocking",
                    f"\"{truncate(conflict['claim'], 160)}\" is stated by "
                    f"{conflict['source_a']['document']} [{conflict['source_a']['source']}] but "
                    f"{conflict['source_b']['document']} [{conflict['source_b']['source']}] says: "
                    f"\"{truncate(conflict['source_b']['excerpt'], 160)}\". The answer must report "
                    "both versions and say that the documents conflict.",
                    conflict["claim_index"], conflict["claim"], conflict["source_b"]["source"]))
        return result

    # ------------------------------------------------------------ completeness
    def _completeness(self, question: str, answer: str, chunks: list[RetrievedChunk]) -> list[dict]:
        """LLM-judged, but only quote-verified findings are kept."""
        if self.judge is None or not chunks:
            return []
        sources = "\n\n".join(f"[{n}] {truncate(c.content, 1200)}" for n, c in enumerate(chunks, 1))
        prompt = (
            "You check whether an ANSWER is complete. List facts that (a) the QUESTION explicitly "
            "asks for, (b) a SOURCE states, and (c) the ANSWER leaves out. Ignore extra details the "
            "question did not ask for. Do not judge correctness.\n"
            'Return JSON: {"missing": [{"source": <source number>, "quote": "<exact words copied '
            'from that source>"}]}. If nothing is missing return {"missing": []}.\n\n'
            f"QUESTION: {question}\n\nSOURCES:\n{sources}\n\nANSWER: {strip_citations(answer)}")
        try:
            data = chat_json(self.judge, [{"role": "user", "content": prompt}], max_tokens=300)
        except LLMError as exc:
            log_event(logger, "completeness_judge_unavailable", reason=str(exc))
            return []
        answer_terms, answer_numbers = _terms(answer), extract_numbers(answer, include_words=True)
        question_terms = _terms(question)
        verified = []
        for item in data.get("missing") or []:
            if not isinstance(item, dict):
                continue
            try:
                source = int(item.get("source"))
            except (TypeError, ValueError):
                continue
            quote = str(item.get("quote") or "").strip()
            if not (1 <= source <= len(chunks)) or len(quote) < 12:
                continue
            # The quote must really be in the source it names...
            if normalize_for_match(quote) not in normalize_for_match(chunks[source - 1].content):
                continue
            # ...must be about what was asked...
            quote_terms = _terms(quote)
            if not quote_terms or not (quote_terms & question_terms):
                continue
            # ...and must not already be covered by the answer.
            covered = len(quote_terms & answer_terms) / len(quote_terms)
            if covered >= 0.6 and extract_numbers(quote) <= answer_numbers:
                continue
            verified.append({"source": source, "quote": quote})
        return verified[:3]


def _refs(numbers: list[int]) -> str:
    return "".join(f"[{n}]" for n in numbers)


def _source_ref(number: int, chunk: RetrievedChunk, excerpt: str | None) -> dict:
    return {"source": number, "document": chunk.document_name, "page": chunk.page_number,
            "version": chunk.version_number, "uploaded": chunk.version_created_at[:10],
            "chunk_id": chunk.chunk_id, "excerpt": truncate(excerpt or chunk.content, 300)}
