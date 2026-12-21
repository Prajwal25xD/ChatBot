"""Evaluation runner.

Runs the dataset in `evaluation/dataset.json` against the real pipeline and
stores the result in `evaluation_results`. The sample corpus is ingested for
a dedicated `eval` user, so evaluation never mixes with (or depends on) the
documents real users uploaded.

Three groups of metrics:
  retrieval   Recall@K, Precision@K, MRR, nDCG@K   (retriever only, raw question)
  generation  faithfulness, answer relevancy, context precision/recall,
              citation accuracy, answer correctness, abstention accuracy
  correction  natural correction rate, and a fault-injection test: a number in
              each verified answer is corrupted, then we measure how often the
              validator catches it and how often the corrector restores it
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.logging import get_logger, log_event
from app.database import chat_repo
from app.database.connection import get_conn
from app.evaluation import metrics as m
from app.ingestion.pipeline import IngestionPipeline
from app.services.chat_service import ChatService
from app.validation.claims import strip_citations

logger = get_logger(__name__)
EVAL_USER = "eval"


def load_dataset(settings: Settings | None = None) -> dict:
    path = Path((settings or get_settings()).evaluation_dir) / "dataset.json"
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_corpus(settings: Settings | None = None) -> int:
    """Ingests the sample documents for the eval user (idempotent). Returns the file count."""
    settings = settings or get_settings()
    folder = Path(settings.evaluation_dir) / "sample_docs"
    if not folder.exists() or not any(folder.iterdir()):
        spec = importlib.util.spec_from_file_location(
            "make_sample_docs", Path(settings.evaluation_dir) / "make_sample_docs.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.main(folder)
    pipeline = IngestionPipeline(settings)
    files = sorted(p for p in folder.iterdir() if p.suffix.lstrip(".") in settings.allowed_extension_set)
    for path in files:
        result = pipeline.register_upload(EVAL_USER, path.name, path.suffix.lstrip("."), path.read_bytes())
        if result.version_id:
            pipeline.process_version(result.document_id, result.version_id)
    return len(files)


def _corrupt_number(answer: str) -> str | None:
    """Changes the first number in the answer body (not a citation marker)."""
    for match in re.finditer(r"(?<![\[\w.,-])\$?(\d[\d,]*)(?![\d\]]|-[A-Za-z0-9])", answer):
        value = int(match.group(1).replace(",", ""))
        wrong = str(value + max(7, value // 3))
        return answer[:match.start(1)] + wrong + answer[match.end(1):]
    return None


class EvaluationRunner:
    def __init__(self, service: ChatService | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.service = service or ChatService(self.settings)

    def start(self, inject_faults: bool = True) -> tuple[str, dict]:
        """Registers the dataset and a 'running' result row. Returns (run_id, dataset)."""
        dataset = load_dataset(self.settings)
        with get_conn() as conn:
            dataset_id = chat_repo.upsert_dataset(
                conn, dataset["name"], dataset.get("description", ""), dataset["items"])
            run_id = chat_repo.create_run(conn, dataset_id, {
                **{k: v for k, v in self.settings.public_dict().items()
                   if k.startswith(("embedding_model", "reranker", "nli", "llm_model", "llm_provider",
                                    "vector_top", "keyword_top", "fusion_top", "final_top", "rrf",
                                    "chunk_", "max_correction", "similarity_th", "rerank_th"))},
                "inject_faults": inject_faults})
        return run_id, dataset

    def execute(self, run_id: str, dataset: dict, inject_faults: bool = True) -> dict:
        try:
            ensure_corpus(self.settings)
            per_item = [self._evaluate_item(item, inject_faults) for item in dataset["items"]]
            summary = self._aggregate(per_item)
            with get_conn() as conn:
                chat_repo.finish_run(conn, run_id, "completed", summary, per_item)
            log_event(logger, "evaluation_completed", run_id=run_id, items=len(per_item))
            return {"run_id": run_id, "status": "completed", "metrics": summary, "per_item": per_item}
        except Exception as exc:  # noqa: BLE001
            logger.exception("evaluation_failed", extra={"run_id": run_id})
            with get_conn() as conn:
                chat_repo.finish_run(conn, run_id, "failed", error=f"{type(exc).__name__}: {exc}"[:500])
            raise

    def run(self, inject_faults: bool = True) -> dict:
        run_id, dataset = self.start(inject_faults)
        return self.execute(run_id, dataset, inject_faults)

    # ------------------------------------------------------------------ per item
    def _evaluate_item(self, item: dict, inject_faults: bool) -> dict:
        question, evidence = item["question"], item.get("evidence", [])
        answerable = item.get("answerable", True)
        k = self.settings.final_top_k
        row: dict = {"id": item["id"], "question": question, "answerable": answerable}

        # Retrieval only, on the raw question (no LLM involved).
        retrieval = self.service.retriever.retrieve(question, EVAL_USER)
        ranked = [c.to_dict() for c in retrieval.best.reranked]
        if answerable:
            row.update({
                "recall_at_k": m.recall_at_k(ranked, evidence, k),
                "precision_at_k": m.precision_at_k(ranked, evidence, k),
                "mrr": m.reciprocal_rank(ranked, evidence),
                "ndcg_at_k": m.ndcg_at_k(ranked, evidence, k),
                "recall_before_rerank": m.recall_at_k(
                    [c.to_dict() for c in retrieval.best.fused], evidence, k),
            })

        # Full pipeline.
        response = self.service.answer(EVAL_USER, question, persist=False)
        context = response["retrieval"]["context"]
        by_source = {c["source"]: c for c in context}
        abstained = response["status"] == "insufficient_evidence"
        scores = response["validation"]["scores"]
        row.update({
            "answer": response["answer"], "status": response["status"],
            "confidence": response["confidence"]["score"],
            "correction_attempts": response["correction"]["attempts"],
            "first_pass_valid": response["validation"].get("first_pass"),
            "abstention_correct": abstained == (not answerable),
            "conflicts_detected": len(response["validation"]["conflicts"]),
            "total_ms": response["timings_ms"]["total_ms"],
        })
        if answerable:
            cited = [by_source[c["source"]] for c in response["citations"] if c["source"] in by_source]
            row.update({
                "context_precision": m.context_precision(context, evidence),
                "context_recall": m.context_recall(context, evidence),
                "faithfulness": None if abstained else scores.get("faithfulness"),
                "answer_relevancy": None if abstained else scores.get("answer_relevance"),
                "answer_correctness": m.answer_correctness(response["answer"], item.get("expected_facts", [])),
                "citation_accuracy": None if abstained else (m.citation_accuracy(cited, evidence) or 0.0),
            })
            if item.get("expects_conflict"):
                row["conflict_reported"] = row["conflicts_detected"] > 0

        # Fault injection: corrupt a number in a verified answer and see whether the
        # validator notices and the corrector repairs it.
        if inject_faults and answerable and response["status"] in ("verified", "corrected") \
                and not item.get("expects_conflict"):
            corrupted = _corrupt_number(response["answer"])
            if corrupted:
                chunks = self.service.retriever.retrieve(question, EVAL_USER).final
                for chunk in chunks:
                    chunk.context_text = chunk.content
                outcome = self.service.corrector.run(question, corrupted, chunks)
                detected = not outcome.attempts[0].report.passed
                restored = outcome.status == "corrected" and m.answer_correctness(
                    strip_citations(outcome.answer), item.get("expected_facts", [])) == 1.0
                row["fault_injection"] = {
                    "detected": detected, "restored": restored, "final_status": outcome.status,
                    "attempts": outcome.correction_attempts,
                    "error_types": [e.type for e in outcome.attempts[0].report.errors],
                }
        return row

    # ----------------------------------------------------------------- aggregate
    def _aggregate(self, rows: list[dict]) -> dict:
        k = self.settings.final_top_k
        answerable = [r for r in rows if r["answerable"]]
        unanswerable = [r for r in rows if not r["answerable"]]

        def avg(key: str, source: list[dict] = answerable) -> float | None:
            return m.mean([r.get(key) for r in source])

        needed_fix = [r for r in rows if r.get("first_pass_valid") is False]
        fixed = [r for r in needed_fix if r["status"] == "corrected"]
        injected = [r["fault_injection"] for r in rows if "fault_injection" in r]
        conflict_items = [r for r in rows if "conflict_reported" in r]
        return {
            "items": len(rows), "answerable_items": len(answerable), "k": k,
            "retrieval": {
                f"recall_at_{k}": avg("recall_at_k"), f"precision_at_{k}": avg("precision_at_k"),
                "mrr": avg("mrr"), f"ndcg_at_{k}": avg("ndcg_at_k"),
                f"recall_at_{k}_before_rerank": avg("recall_before_rerank"),
            },
            "generation": {
                "faithfulness": avg("faithfulness"), "answer_relevancy": avg("answer_relevancy"),
                "context_precision": avg("context_precision"), "context_recall": avg("context_recall"),
                "citation_accuracy": avg("citation_accuracy"),
                "answer_correctness": avg("answer_correctness"),
                "answered_rate": m.mean([float(r["status"] != "insufficient_evidence") for r in answerable]),
                "abstention_accuracy_unanswerable": m.mean(
                    [float(r["abstention_correct"]) for r in unanswerable]),
                "conflict_detection_rate": m.mean([float(r["conflict_reported"]) for r in conflict_items]),
            },
            "correction": {
                "first_pass_valid_rate": m.mean(
                    [float(r["first_pass_valid"]) for r in rows if r.get("first_pass_valid") is not None]),
                "answers_needing_correction": len(needed_fix),
                "correction_success_rate": m.mean([float(r in fixed) for r in needed_fix]),
                "fault_injection_cases": len(injected),
                "fault_detection_rate": m.mean([float(f["detected"]) for f in injected]),
                "fault_correction_success_rate": m.mean([float(f["restored"]) for f in injected]),
            },
            "latency": {"avg_total_ms": avg("total_ms", rows)},
        }
