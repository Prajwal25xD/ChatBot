"""HTTP-level tests through FastAPI's TestClient (background tasks run inline)."""
import pytest

pytestmark = [pytest.mark.integration, pytest.mark.models]
ALICE = {"X-User-Id": "api_alice"}
BOB = {"X-User-Id": "api_bob"}

POLICY = b"""Parking Policy

Permits
Each employee may register up to 2 vehicles. A parking permit costs $40 per month and is deducted from payroll.

Visitors
Visitor parking is limited to 4 hours and must be booked through reception.
"""


@pytest.fixture(scope="module")
def client(corpus):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def parking(client):
    response = client.post("/api/documents/upload", headers=ALICE,
                           files={"file": ("parking_policy.txt", POLICY, "text/plain")})
    assert response.status_code == 202, response.text
    assert response.json()["outcome"] == "created"
    return response.json()["document"]["id"]


def test_health_and_config_hide_secrets(client):
    health = client.get("/api/health").json()
    assert health["database"] == "ok" and health["embeddings"]["active_model"]
    config = client.get("/api/config").json()
    assert "database_url" not in config and "openai_api_key" not in config and "api_key" not in config


def test_upload_lifecycle(client, parking):
    detail = client.get(f"/api/documents/{parking}", headers=ALICE).json()
    assert detail["document"]["status"] == "ready" and detail["document"]["version_number"] == 1
    assert detail["chunks"] and detail["versions"][0]["is_current"]

    duplicate = client.post("/api/documents/upload", headers=ALICE,
                            files={"file": ("parking_policy.txt", POLICY, "text/plain")})
    assert duplicate.json()["outcome"] == "duplicate"

    names = [d["filename"] for d in client.get("/api/documents", headers=ALICE).json()["documents"]]
    assert names == ["parking_policy.txt"]

    download = client.get(f"/api/documents/{parking}/file", headers=ALICE)
    assert download.status_code == 200 and download.content == POLICY


def test_upload_validation(client):
    def upload(name, data):
        return client.post("/api/documents/upload", headers=ALICE, files={"file": (name, data)})

    assert upload("malware.exe", b"MZ...").status_code == 415
    assert upload("fake.pdf", b"this is not a pdf").status_code == 400
    assert upload("empty.txt", b"").status_code == 400
    assert upload("../../etc/passwd", b"x").status_code == 400  # no extension after sanitising
    assert client.post("/api/documents/upload", headers={"X-User-Id": "bad id!"},
                       files={"file": ("a.txt", b"hello")}).status_code == 400


def test_document_access_control(client, parking):
    assert client.get(f"/api/documents/{parking}", headers=BOB).status_code == 404
    assert client.get(f"/api/documents/{parking}/file", headers=BOB).status_code == 404
    assert client.delete(f"/api/documents/{parking}", headers=BOB).status_code == 404
    assert client.post(f"/api/documents/{parking}/reprocess", headers=BOB).status_code == 404
    assert client.get("/api/documents", headers=BOB).json()["documents"] == []
    hits = client.post("/api/retrieval/search", headers=BOB, json={"query": "parking permit cost"}).json()
    assert hits["final_results"] == [] and hits["vector_results"] == []


def test_search_endpoint_exposes_every_stage(client, parking):
    body = client.post("/api/retrieval/search", headers=ALICE,
                       json={"query": "How much is a parking permit?", "final_top_k": 2}).json()
    assert body["sufficient"] and len(body["final_results"]) <= 2
    top = body["final_results"][0]
    assert "$40 per month" in top["content"] and top["document_name"] == "parking_policy.txt"
    assert top["rerank_score"] is not None and top["rrf_score"] is not None
    assert body["vector_results"] and body["keyword_results"] and body["rrf_results"]

    keyword_only = client.post("/api/retrieval/search", headers=ALICE,
                               json={"query": "parking permit", "mode": "keyword"}).json()
    assert keyword_only["vector_results"] == [] and keyword_only["keyword_results"]


def test_request_validation_does_not_echo_input(client):
    response = client.post("/api/chat", json={"question": "   "})
    assert response.status_code == 422 and response.json()["errors"][0]["field"] == "question"
    assert client.post("/api/chat", json={"question": "x" * 5000}).status_code == 422
    assert client.post("/api/retrieval/search", json={"query": "a", "final_top_k": 9999}).status_code == 422
    assert client.post("/api/chat", json={"question": "hi", "conversation_id": "not-a-uuid"}).status_code == 422
    assert client.get("/api/chat/00000000-0000-0000-0000-000000000000").status_code == 404
    # SQL metacharacters are just text to a parameterised query.
    injection = client.post("/api/retrieval/search", headers=ALICE,
                            json={"query": "'; DROP TABLE documents; --"})
    assert injection.status_code == 200
    assert client.get("/api/documents", headers=ALICE).status_code == 200


def test_validate_endpoint_with_supplied_context(client):
    payload = {"question": "How much is a parking permit?",
               "contexts": [{"text": "A parking permit costs $40 per month.", "document_name": "p.txt"}]}
    good = client.post("/api/validation/validate", json={**payload, "answer": "A parking permit costs $40 per month [1]."}).json()
    assert good["report"]["passed"] and good["confidence"]["label"] == "high"
    bad = client.post("/api/validation/validate", json={**payload, "answer": "A parking permit costs $75 per month [1]."}).json()
    assert not bad["report"]["passed"]
    assert bad["report"]["errors"][0]["type"] == "incorrect_numerical_values"


@pytest.mark.llm
def test_chat_end_to_end_with_followup_feedback_and_history(client, parking):
    first = client.post("/api/chat", headers=ALICE, json={"question": "How much does a parking permit cost?"})
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["status"] in ("verified", "corrected"), body["answer"]
    assert "40" in body["answer"] and body["question"] == "How much does a parking permit cost?"
    citation = body["citations"][0]
    assert citation["document_name"] == "parking_policy.txt" and citation["chunk_id"] and citation["excerpt"]
    assert citation["url"].startswith(f"/api/documents/{parking}/file")
    assert body["validation"]["passed"] and body["validation"]["scores"]["faithfulness"] == 1.0
    assert 0 < body["confidence"]["score"] <= 1
    debug = body["debug"]
    assert debug["original_query"] and debug["rewritten_query"] and debug["generated_answer"]
    stage = debug["retrieval"][0]
    assert stage["vector_results"] and stage["rrf_results"] and stage["reranked_results"]
    assert "reasoning" not in str(debug.keys()).lower()

    # Follow-up that only makes sense with the conversation history.
    follow = client.post("/api/chat", headers=ALICE, json={
        "question": "And how many vehicles can each employee register?",
        "conversation_id": body["conversation_id"]}).json()
    assert follow["conversation_id"] == body["conversation_id"]
    assert "2" in follow["answer"] and follow["status"] in ("verified", "corrected")

    # Feedback is stored, updatable, and only for the message's owner.
    feedback = {"message_id": body["message_id"], "rating": "negative",
                "reason": "wrong currency", "suggested_correction": "It is 40 EUR"}
    assert client.post("/api/feedback", headers=BOB, json=feedback).status_code == 404
    stored = client.post("/api/feedback", headers=ALICE, json=feedback).json()["feedback"]
    assert stored["rating"] == "negative" and stored["review_status"] == "unreviewed"
    assert client.post("/api/feedback", headers=ALICE,
                       json={"message_id": body["message_id"], "rating": "positive"}).status_code == 200

    history = client.get("/api/chat/history", headers=ALICE).json()["conversations"]
    assert history[0]["id"] == body["conversation_id"] and history[0]["message_count"] == 4
    messages = client.get(f"/api/chat/{body['conversation_id']}", headers=ALICE).json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[1]["feedback"] == "positive" and messages[1]["details"]["validation"]["passed"]
    assert client.get(f"/api/chat/{body['conversation_id']}", headers=BOB).status_code == 404

    # Feedback never alters the knowledge base.
    again = client.post("/api/chat", headers=ALICE, json={"question": "How much does a parking permit cost?"}).json()
    assert "EUR" not in again["answer"]

    metrics = client.get("/api/evaluation/metrics").json()
    assert metrics["operational"]["answers"]["total"] >= 3 and metrics["feedback"]["positive"] >= 1


@pytest.mark.llm
def test_chat_refuses_when_documents_do_not_contain_the_answer(client, parking):
    body = client.post("/api/chat", headers=ALICE,
                       json={"question": "What is the boiling point of tungsten?"}).json()
    assert body["status"] == "insufficient_evidence" and body["citations"] == []
    assert body["confidence"]["score"] is None
    small_talk = client.post("/api/chat", headers=ALICE, json={"question": "Thanks!"}).json()
    assert small_talk["status"] == "no_retrieval"


def test_reprocess_and_delete(client, parking):
    response = client.post(f"/api/documents/{parking}/reprocess", headers=ALICE)
    assert response.status_code == 202
    detail = client.get(f"/api/documents/{parking}", headers=ALICE).json()
    assert detail["document"]["status"] == "ready" and detail["document"]["version_number"] == 2
    assert detail["document"]["chunks_embedded"] == 0  # unchanged text: vectors reused

    assert client.delete(f"/api/documents/{parking}", headers=ALICE).status_code == 200
    assert client.get(f"/api/documents/{parking}", headers=ALICE).status_code == 404
    assert client.get("/api/documents", headers=ALICE).json()["documents"] == []
