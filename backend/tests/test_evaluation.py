import pytest

from app.core.security import RateLimiter
from app.evaluation import metrics as m
from app.evaluation.runner import _corrupt_number

EVIDENCE = [{"document": "a.pdf", "contains": "24 days"}, {"document": "b.pdf", "contains": "5 unused"}]


def c(doc, text):
    return {"document_name": doc, "content": text}


RANKED = [c("x.pdf", "noise"), c("a.pdf", "They get 24 days."), c("a.pdf", "other"),
          c("b.pdf", "carry 5 unused days"), c("x.pdf", "noise")]


def test_retrieval_metrics():
    assert m.recall_at_k(RANKED, EVIDENCE, 2) == 0.5
    assert m.recall_at_k(RANKED, EVIDENCE, 5) == 1.0
    assert m.precision_at_k(RANKED, EVIDENCE, 5) == pytest.approx(2 / 5)
    assert m.precision_at_k(RANKED[:2], EVIDENCE, 5) == pytest.approx(1 / 5)  # short lists not rewarded
    assert m.reciprocal_rank(RANKED, EVIDENCE) == 0.5
    assert m.reciprocal_rank(RANKED[:1], EVIDENCE) == 0.0
    perfect = [RANKED[1], RANKED[3]]
    assert m.ndcg_at_k(perfect, EVIDENCE, 5) == pytest.approx(1.0)
    assert 0 < m.ndcg_at_k(RANKED, EVIDENCE, 5) < 1
    # Same document but without the gold snippet is not relevant.
    assert m.relevance_flags([c("a.pdf", "unrelated text")], EVIDENCE) == [False]


def test_context_and_answer_metrics():
    assert m.context_precision([RANKED[1], RANKED[3]], EVIDENCE) == 1.0
    assert m.context_precision(RANKED, EVIDENCE) == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert m.context_recall(RANKED[:3], EVIDENCE) == 0.5
    assert m.answer_correctness("It costs $14,250 and expires March 31.", ["14250", "march 31"]) == 1.0
    assert m.answer_correctness("It costs $9,400.", ["14250", "9400"]) == 0.5
    assert m.citation_accuracy([RANKED[1], RANKED[0]], EVIDENCE) == 0.5
    assert m.citation_accuracy([], EVIDENCE) is None
    assert m.mean([1.0, None, 0.5]) == 0.75 and m.mean([None]) is None


def test_fault_injection_changes_a_number_but_not_a_citation():
    corrupted = _corrupt_number("Employees get 24 days of leave [1].")
    assert corrupted == "Employees get 32 days of leave [1]."
    assert _corrupt_number("The Courier Bot XL costs $14,250 [3].") == "The Courier Bot XL costs $19,000 [3]."[:0] + \
        "The Courier Bot XL costs $19000 [3]."
    assert _corrupt_number("No digits here [2].") is None


def test_rate_limiter_sliding_window():
    limiter = RateLimiter(per_minute=3)
    assert [limiter.allow("a") for _ in range(4)] == [True, True, True, False]
    assert limiter.allow("b")  # per-client
    assert RateLimiter(0).allow("a")  # 0 disables


@pytest.mark.integration
@pytest.mark.models
@pytest.mark.llm
def test_runner_on_a_small_slice(db, monkeypatch):
    from app.database import chat_repo
    from app.database.connection import get_conn
    from app.evaluation import runner as runner_module

    full = runner_module.load_dataset()
    wanted = {"q06", "q15", "q25"}
    monkeypatch.setattr(runner_module, "load_dataset", lambda settings=None: {
        **full, "name": "slice", "items": [i for i in full["items"] if i["id"] in wanted]})

    result = runner_module.EvaluationRunner().run(inject_faults=True)
    metrics = result["metrics"]
    assert metrics["items"] == 3 and metrics["answerable_items"] == 2
    assert metrics["retrieval"]["recall_at_5"] == 1.0 and metrics["retrieval"]["mrr"] == 1.0
    assert metrics["generation"]["abstention_accuracy_unanswerable"] == 1.0
    assert metrics["generation"]["answer_correctness"] >= 0.5
    assert metrics["correction"]["fault_injection_cases"] >= 1
    assert metrics["correction"]["fault_detection_rate"] == 1.0
    with get_conn() as conn:
        stored = chat_repo.list_runs(conn, limit=1, with_items=True)[0]
    assert stored["status"] == "completed" and len(stored["per_item"]) == 3
