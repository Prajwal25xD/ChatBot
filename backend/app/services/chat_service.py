"""End-to-end question answering: the pipeline that ties every module together.

query understanding -> hybrid retrieval (+ adaptive retries) -> compression ->
grounded generation -> independent validation -> automatic correction ->
confidence -> persistence.
"""
from __future__ import annotations

import re
import time
from functools import lru_cache

from app.core.config import Settings, get_settings
from app.core.logging import Timings, get_logger, log_event
from app.core.text import truncate
from app.correction.corrector import AnswerCorrector, CorrectionOutcome
from app.database import chat_repo
from app.database.connection import get_conn
from app.generation.generator import NOT_FOUND, AnswerGenerator
from app.generation.llm import get_llm, get_validator_llm
from app.query_processing.processor import ProcessedQuery, QueryProcessor
from app.retrieval.compression import ContextCompressor
from app.retrieval.hybrid import HybridRetriever, RetrievalOptions, merge_results
from app.retrieval.types import RetrievalResult, RetrievedChunk
from app.services.overview import (PROMPT, TERMS_PROMPT, WHY_REPLY, is_overview_request,
                                   is_why_question, sample_chunks, wants_terms)
from app.validation.claims import CITATION
from app.validation.confidence import compute_confidence
from app.validation.validator import AnswerValidator, ValidationReport

logger = get_logger(__name__)
CHITCHAT_REPLY = ("Hello! I answer questions using the documents you have uploaded, and I check "
                  "every answer against them. Ask me anything about your documents.")
SNIPPET = 320


class ChatService:
    def __init__(self, settings: Settings | None = None, *, retriever: HybridRetriever | None = None,
                 processor: QueryProcessor | None = None, generator: AnswerGenerator | None = None,
                 validator: AnswerValidator | None = None) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or HybridRetriever(self.settings)
        self.processor = processor or QueryProcessor(get_llm(), self.settings)
        self.generator = generator or AnswerGenerator(get_llm(), self.settings)
        self.validator = validator or AnswerValidator(judge=get_validator_llm(), settings=self.settings)
        self.compressor = ContextCompressor(self.settings, self.retriever.embedder)
        self.corrector = AnswerCorrector(self.generator, self.validator, self.settings)

    # ------------------------------------------------------------------ public
    def answer(self, user: str, question: str, conversation_id: str | None = None,
               document_ids: list[str] | None = None, persist: bool = True) -> dict:
        started = time.perf_counter()
        timings = Timings()

        history: list[dict] = []
        if persist:
            with get_conn() as conn:
                if conversation_id:
                    if chat_repo.get_conversation(conn, conversation_id, user) is None:
                        raise LookupError("Conversation not found")
                    history = chat_repo.recent_history(conn, conversation_id, self.settings.history_turns)
                else:
                    conversation_id = str(chat_repo.create_conversation(
                        conn, user, truncate(question, 80))["id"])

        with timings.measure("query_processing_ms"):
            # Overview requests need no rewriting, so skip that LLM call.
            processed = (ProcessedQuery(original=question, search_query=question, intent="overview")
                         if is_overview_request(question) else self.processor.process(question, history))

        if is_why_question(question):
            response = self._simple_response(question, processed, WHY_REPLY, "no_retrieval")
        elif processed.intent == "chitchat":
            response = self._simple_response(question, processed, CHITCHAT_REPLY, "no_retrieval")
        elif is_overview_request(question):
            response = self._overview(user, question, processed, document_ids, timings)
        else:
            response = self._answer_from_documents(user, question, processed, history,
                                                   document_ids, timings)

        timings["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
        response["timings_ms"] = dict(timings)
        response["conversation_id"] = conversation_id
        if persist:
            response["message_id"] = self._persist(conversation_id, question, response)
        log_event(logger, "chat_answered", status=response["status"],
                  correction_attempts=response["correction"]["attempts"],
                  confidence=response["confidence"]["score"], **timings)
        return response

    # ---------------------------------------------------------------- pipeline
    def _answer_from_documents(self, user: str, question: str, processed: ProcessedQuery,
                               history: list[dict], document_ids: list[str] | None,
                               timings: Timings) -> dict:
        opts = RetrievalOptions.from_settings(self.settings, document_ids=document_ids)

        # Evidence for each (sub-)query, then merged.
        with timings.measure("retrieval_ms"):
            results = [self.retriever.retrieve(q, user, opts, expand=self.processor.expand)
                       for q in processed.retrieval_queries]
        chunks = results[0].final if len(results) == 1 else merge_results(results, opts.final_top_k)
        sufficient = any(r.sufficient for r in results)
        retrieval = self._retrieval_debug(results, sufficient)

        if not chunks:
            # Nothing cleared the relevance bar: say so instead of letting the LLM improvise.
            response = self._simple_response(question, processed, NOT_FOUND, "insufficient_evidence")
            response["retrieval"] = retrieval
            response["debug"]["retrieval"] = retrieval["attempts"]
            return response

        with timings.measure("compression_ms"):
            compression = self.compressor.compress(processed.search_query, chunks)

        with timings.measure("generation_ms"):
            generated = self.generator.generate(question, chunks, history, processed.search_query)

        narrow = RetrievalOptions.from_settings(self.settings, document_ids=document_ids,
                                                final_top_k=2, adaptive=False)
        with timings.measure("validation_and_correction_ms"):
            outcome = self.corrector.run(
                question, generated.answer, chunks, history=history,
                search_query=processed.search_query,
                retrieve_more=lambda claim: self.retriever.retrieve(claim, user, narrow).final)
        timings["generation_ms"] = round(timings["generation_ms"] + outcome.llm_ms, 1)
        timings["validation_ms"] = sum(a.report.validation_ms for a in outcome.attempts)

        confidence = compute_confidence(outcome.report, outcome.chunks)
        return {
            "question": question,
            "answer": outcome.answer,
            "status": outcome.status,
            "citations": self._citations(outcome.answer, outcome.chunks, outcome.report),
            "confidence": confidence,
            "validation": self._validation_summary(outcome),
            "correction": {
                "attempts": outcome.correction_attempts,
                "corrected": outcome.status == "corrected",
                "history": [a.to_dict() for a in outcome.attempts],
            },
            "retrieval": {**retrieval, "context": [
                {"source": n, **c.to_dict()} for n, c in enumerate(outcome.chunks, start=1)]},
            "debug": {
                "original_query": question,
                "rewritten_query": processed.search_query,
                "query_understanding": processed.to_dict(),
                "retrieval": retrieval["attempts"],
                "compression": compression,
                "generated_answer": outcome.attempts[0].answer,
                "validation_report": outcome.attempts[0].report.to_dict(),
                "detected_errors": [e.__dict__ for e in outcome.attempts[0].report.errors],
                "corrected_answer": outcome.answer if outcome.status == "corrected" else None,
                "final_validation_report": outcome.report.to_dict(),
                "models": {"generator": f"{self.generator.llm.provider}:{self.generator.llm.model}",
                           "embedding": self.settings.embedding_model,
                           "reranker": self.settings.reranker_model,
                           **outcome.report.validator},
            },
        }

    def _overview(self, user: str, question: str, processed: ProcessedQuery,
                  document_ids: list[str] | None, timings: Timings) -> dict:
        """Summarises the whole document batch by batch; each batch is checked
        against its own chunks and unsupported sentences are dropped."""
        chunks, total = sample_chunks(user, question, document_ids, self.settings.overview_max_chunks)
        if not chunks:
            return self._simple_response(question, processed, NOT_FOUND, "insufficient_evidence")
        size = self.settings.overview_batch
        sections = [("Summary", PROMPT)] + ([("Important terms", TERMS_PROMPT)] if wants_terms(question) else [])
        kept: dict[str, list] = {title: [] for title, _ in sections}
        drafts, errors, removed = [], [], 0
        for title, prompt in sections:
            for start in range(0, len(chunks), size):
                batch = chunks[start:start + size]
                with timings.measure("generation_ms"):
                    draft = self.generator.generate(prompt, batch).answer
                with timings.measure("validation_and_correction_ms"):
                    report = self.validator.validate(question, draft, batch,
                                                     check_completeness=False, check_relevance=False)
                drafts.append(draft)
                errors += report.errors
                for claim in report.claims:
                    if not claim.is_factual:
                        continue
                    if claim.verdict != "supported":
                        removed += 1
                        continue
                    # renumber batch-local sources to document-wide ones
                    claim.best_source += start
                    claim.supporting_sources = [n + start for n in claim.supporting_sources]
                    claim.citations, claim.citation_status = [claim.best_source], "correct"
                    claim.index = sum(len(v) for v in kept.values())
                    kept[title].append(claim)

        claims = [c for v in kept.values() for c in v]
        answer = "\n\n".join(
            f"**{title}**\n" + "\n".join(f"- {c.text.rstrip('.')} [{c.best_source}]." for c in v)
            for title, v in kept.items() if v)
        report = ValidationReport(
            passed=bool(claims), abstained=not claims, claims=claims, errors=[], conflicts=[],
            scores={"faithfulness": 1.0 if claims else 0.0, "citation_accuracy": 1.0 if claims else 0.0,
                    "claims_total": len(claims), "claims_supported": len(claims)})
        draft = "\n\n".join(drafts)
        status = "insufficient_evidence" if not claims else ("corrected" if removed else "verified")
        names = ", ".join(dict.fromkeys(c.document_name for c in chunks))
        final = (f"Overview of {names}, covering {len(chunks)} of {total} sections:\n\n{answer}"
                 if claims else NOT_FOUND)

        response = self._simple_response(question, processed, final, status)
        response.update({
            "citations": self._citations(answer, chunks, report),
            "validation": {"passed": bool(claims), "abstained": not claims, "scores": report.scores,
                           "errors": [], "warnings": [], "claims": report.to_dict()["claims"],
                           "conflicts": [], "first_pass": not removed, "validation_ms": 0},
            "correction": {"attempts": 1 if removed else 0, "corrected": bool(removed and claims), "history": [
                {"attempt": 0, "answer": draft, "actions": [], "passed": not removed, "validation_ms": 0,
                 "scores": report.scores, "errors": [e.__dict__ for e in errors]},
                {"attempt": 1, "answer": answer, "actions": [f"removed_{removed}_unsupported_statements"],
                 "passed": bool(claims), "validation_ms": 0, "scores": report.scores, "errors": []},
            ][:2 if removed else 1]},
            "retrieval": {"sufficient": True, "attempts": [], "context": [
                {"source": n, **c.to_dict()} for n, c in enumerate(chunks, start=1)]},
        })
        response["debug"].update({"generated_answer": draft,
                                  "detected_errors": [e.__dict__ for e in errors]})
        return response

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _simple_response(question: str, processed: ProcessedQuery, answer: str, status: str) -> dict:
        return {
            "question": question, "answer": answer, "status": status, "citations": [],
            "confidence": {"score": None, "label": "not_applicable", "components": {}, "caps": []},
            "validation": {"passed": None, "abstained": status == "insufficient_evidence",
                           "scores": {}, "errors": [], "warnings": [], "claims": [], "conflicts": []},
            "correction": {"attempts": 0, "corrected": False, "history": []},
            "retrieval": {"sufficient": False, "attempts": [], "context": []},
            "debug": {"original_query": question, "rewritten_query": processed.search_query,
                      "query_understanding": processed.to_dict(), "retrieval": []},
        }

    @staticmethod
    def _validation_summary(outcome: CorrectionOutcome) -> dict:
        report: ValidationReport = outcome.report
        data = report.to_dict()
        return {
            "passed": report.passed, "abstained": report.abstained, "scores": report.scores,
            "errors": [e for e in data["errors"] if e["severity"] == "blocking"],
            "warnings": [e for e in data["errors"] if e["severity"] == "warning"],
            "claims": data["claims"], "conflicts": report.conflicts,
            "first_pass": outcome.attempts[0].report.passed,
            "validation_ms": report.validation_ms,
        }

    @staticmethod
    def _citations(answer: str, chunks: list[RetrievedChunk], report: ValidationReport) -> list[dict]:
        """One entry per source number cited in the final answer."""
        numbers: list[int] = []
        for group in CITATION.findall(answer):
            for part in re.split(r"[,;]", group):
                n = int(part)
                if 1 <= n <= len(chunks) and n not in numbers:
                    numbers.append(n)
        # Prefer the exact evidence window the validator matched as the excerpt.
        evidence = {c.best_source: c.evidence for c in report.claims
                    if c.verdict == "supported" and c.evidence}
        citations = []
        for n in numbers:
            chunk = chunks[n - 1]
            url = f"/api/documents/{chunk.document_id}/file"
            if chunk.page_number and chunk.doc_type == "pdf":
                url += f"#page={chunk.page_number}"
            citations.append({
                "source": n, "chunk_id": chunk.chunk_id, "document_id": chunk.document_id,
                "document_name": chunk.document_name, "page_number": chunk.page_number,
                "section_heading": chunk.section_heading, "version": chunk.version_number,
                "excerpt": truncate(evidence.get(n) or chunk.content, 400), "url": url,
                "rerank_score": round(chunk.rerank_score, 4) if chunk.rerank_score is not None else None,
            })
        return citations

    @staticmethod
    def _retrieval_debug(results: list[RetrievalResult], sufficient: bool) -> dict:
        def brief(chunks: list[RetrievedChunk], limit: int = 20) -> list[dict]:
            return [c.to_dict(max_chars=SNIPPET) for c in chunks[:limit]]

        attempts = []
        for result in results:
            for attempt in result.attempts:
                attempts.append({
                    **attempt.summary(), "selected": attempt is result.best,
                    "vector_results": brief(attempt.vector), "keyword_results": brief(attempt.keyword),
                    "rrf_results": brief(attempt.fused), "reranked_results": brief(attempt.reranked),
                    "final_results": brief(attempt.final),
                })
        return {"sufficient": sufficient, "attempts": attempts, "context": [],
                "timings_ms": [r.timings_ms for r in results]}

    def _persist(self, conversation_id: str, question: str, response: dict) -> str:
        debug = response["debug"]
        with get_conn() as conn:
            chat_repo.add_message(conn, conversation_id, "user", question)
            details = {k: response[k] for k in ("confidence", "validation", "correction", "retrieval",
                                                "debug", "timings_ms")}
            message = chat_repo.add_message(
                conn, conversation_id, "assistant", response["answer"],
                rewritten_query=debug.get("rewritten_query"), answer_status=response["status"],
                confidence=response["confidence"]["score"],
                correction_attempts=response["correction"]["attempts"],
                citations=response["citations"], details=details)
            message_id = str(message["id"])

            selected = [a for a in response["retrieval"]["attempts"] if a.get("selected")]
            if selected:
                best = selected[0]
                keys = ("chunk_id", "document_id", "page_number", "vector_score", "keyword_score",
                        "rrf_score", "rerank_score")
                chat_repo.log_retrieval(
                    conn, message_id, query_chars=len(question), strategy=best["strategy"],
                    attempts=len(response["retrieval"]["attempts"]),
                    vector_count=best["vector_count"], keyword_count=best["keyword_count"],
                    fused_count=best["fused_count"], reranked_count=best["final_count"],
                    top_score=best["top_score"], sufficient=response["retrieval"]["sufficient"],
                    timings_ms=response["timings_ms"],
                    results=[{k: c.get(k) for k in keys} for c in best["final_results"]])
            for attempt in response["correction"]["history"]:
                scores = attempt["scores"]
                chat_repo.log_validation(
                    conn, message_id, attempt["attempt"], attempt["passed"], scores,
                    # type + severity only: claim text stays out of the log table
                    [{"type": e["type"], "severity": e["severity"]} for e in attempt["errors"]],
                    scores.get("claims_total", 0), scores.get("claims_supported", 0),
                    attempt.get("validation_ms", 0))
        return message_id


@lru_cache
def get_chat_service() -> ChatService:
    return ChatService()
