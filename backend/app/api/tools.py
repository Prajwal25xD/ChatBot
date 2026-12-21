"""Retrieval, validation and evaluation endpoints (inspection / tooling)."""
from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from app.api.schemas import EvaluationRunRequest, SearchRequest, ValidateRequest
from app.core.security import get_current_user
from app.database import chat_repo
from app.database.connection import get_conn
from app.evaluation.runner import EvaluationRunner
from app.retrieval.hybrid import RetrievalOptions
from app.retrieval.types import RetrievedChunk
from app.services.chat_service import ChatService, get_chat_service
from app.validation.confidence import compute_confidence

router = APIRouter(prefix="/api", tags=["tools"])


@router.post("/retrieval/search")
def search(request: SearchRequest, user: str = Depends(get_current_user),
           service: ChatService = Depends(get_chat_service)):
    """Runs retrieval only and returns every stage's results with scores."""
    overrides = request.model_dump(exclude={"query", "document_ids"})
    opts = RetrievalOptions.from_settings(
        service.settings, **overrides,
        document_ids=[str(d) for d in request.document_ids] if request.document_ids else None)
    result = service.retriever.retrieve(request.query, user, opts)
    best = result.best
    return {
        "query": request.query, "mode": request.mode, "sufficient": result.sufficient,
        "attempts": [a.summary() for a in result.attempts], "selected_strategy": best.strategy,
        "timings_ms": result.timings_ms,
        "vector_results": [c.to_dict() for c in best.vector],
        "keyword_results": [c.to_dict() for c in best.keyword],
        "rrf_results": [c.to_dict() for c in best.fused],
        "reranked_results": [c.to_dict() for c in best.reranked],
        "final_results": [c.to_dict() for c in best.final],
    }


@router.post("/validation/validate")
def validate(request: ValidateRequest, user: str = Depends(get_current_user),
             service: ChatService = Depends(get_chat_service)):
    """Validates an arbitrary answer against evidence, claim by claim."""
    if request.contexts:
        chunks = [
            RetrievedChunk(chunk_id=f"context-{i}", document_id=f"context-{i}",
                           document_name=c.document_name, doc_type="txt", version_number=1,
                           version_created_at="1970-01-01T00:00:00", chunk_index=i, content=c.text,
                           page_number=c.page_number)
            for i, c in enumerate(request.contexts, start=1)]
        # Supplied contexts have no retrieval scores yet; score them (order is kept).
        service.retriever.reranker.rerank(request.question, chunks, len(chunks))
    else:
        chunks = service.retriever.retrieve(request.question, user).final
    if not chunks:
        raise HTTPException(422, "No evidence available: provide `contexts` or upload documents")
    report = service.validator.validate(request.question, request.answer, chunks)
    return {
        "report": report.to_dict(),
        "confidence": compute_confidence(report, chunks),
        "sources": [{"source": n, **c.to_dict(max_chars=600)} for n, c in enumerate(chunks, start=1)],
    }


@router.get("/evaluation/metrics")
def evaluation_metrics(run_id: UUID | None = None, _: str = Depends(get_current_user)):
    """Latest offline evaluation runs plus live numbers from production logs.
    Pass ?run_id= for one run including its per-question rows."""
    with get_conn() as conn:
        if run_id:
            run = chat_repo.get_run(conn, str(run_id))
            if run is None:
                raise HTTPException(404, "Evaluation run not found")
            return {"run": run}
        runs = chat_repo.list_runs(conn, limit=10)
        return {
            "latest": next((r for r in runs if r["status"] == "completed"), None),
            "runs": runs,
            "operational": chat_repo.operational_metrics(conn),
            "feedback": chat_repo.feedback_summary(conn),
        }


@router.post("/evaluation/run", status_code=202)
def run_evaluation(request: EvaluationRunRequest, background: BackgroundTasks,
                   _: str = Depends(get_current_user),
                   service: ChatService = Depends(get_chat_service)):
    """Starts an evaluation in the background; poll GET /api/evaluation/metrics."""
    with get_conn() as conn:
        if any(r["status"] == "running" for r in chat_repo.list_runs(conn, limit=3)):
            raise HTTPException(409, "An evaluation run is already in progress")
    runner = EvaluationRunner(service)
    try:
        run_id, dataset = runner.start(request.inject_faults)
    except FileNotFoundError as exc:
        raise HTTPException(500, "evaluation/dataset.json not found") from exc

    def job() -> None:
        try:
            runner.execute(run_id, dataset, request.inject_faults)
        except Exception:  # noqa: BLE001 - already recorded on the run row
            pass

    background.add_task(job)
    return {"run_id": run_id, "status": "running", "items": len(dataset["items"])}
