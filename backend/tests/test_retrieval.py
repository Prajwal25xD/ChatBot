import pytest

from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.types import RetrievedChunk


def _chunk(cid: str, **kw) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, document_id="d", document_name="doc.txt", doc_type="txt",
                          version_number=1, version_created_at="2026-01-01T00:00:00", chunk_index=0,
                          content=f"text {cid}", **kw)


# ----------------------------------------------------------------- unit: RRF
def test_rrf_scores_dedupes_and_merges_scores():
    vector = [_chunk("a", vector_score=0.9, vector_rank=1), _chunk("b", vector_score=0.8, vector_rank=2)]
    keyword = [_chunk("b", keyword_score=0.5, keyword_rank=1), _chunk("c", keyword_score=0.4, keyword_rank=2)]
    fused = reciprocal_rank_fusion([(vector, 1.0), (keyword, 1.0)], k=60)
    assert [c.chunk_id for c in fused] == ["b", "a", "c"]
    b = fused[0]
    assert b.rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert b.vector_score == 0.8 and b.keyword_score == 0.5  # both retrievers' scores kept
    assert len({c.chunk_id for c in fused}) == len(fused)


def test_rrf_weights_and_top_k():
    vector = [_chunk("a"), _chunk("b")]
    keyword = [_chunk("c"), _chunk("d")]
    fused = reciprocal_rank_fusion([(vector, 1.0), (keyword, 3.0)], k=60, top_k=3)
    assert [c.chunk_id for c in fused] == ["c", "d", "a"]


# ------------------------------------------------------ integration: search
integration = [pytest.mark.integration, pytest.mark.models]


@pytest.fixture(scope="module")
def retriever(corpus):
    from app.retrieval.hybrid import HybridRetriever

    return HybridRetriever()


@pytest.mark.integration
@pytest.mark.models
def test_vector_search_finds_paraphrase(retriever):
    # No keyword overlap with "annual leave" wording.
    emb = retriever.embedder.embed_query("How much vacation time do staff get each year?")
    hits = retriever.vector.search(emb, "default", top_k=5)
    assert hits and hits[0].document_name == "employee_handbook.pdf"
    assert any("24 days of paid annual leave" in h.content for h in hits[:3])
    assert hits[0].vector_score >= hits[-1].vector_score


@pytest.mark.integration
@pytest.mark.models
def test_keyword_search_finds_exact_identifier(retriever):
    hits = retriever.keyword.search("MR-20 warranty", "default", top_k=5)
    assert hits and hits[0].document_name == "product_catalog.csv"
    assert "Courier Bot XL" in hits[0].content
    assert retriever.keyword.search("zzzqqq", "default", top_k=5) == []


@pytest.mark.integration
@pytest.mark.models
@pytest.mark.parametrize("question,document,evidence", [
    ("How long is the probation period?", "employee_handbook.pdf", "probation period of 90 days"),
    ("What is the minimum password length?", "it_security_policy.docx", "at least 14 characters"),
    ("What does the Premium support plan cost per month?", "support_plans.xlsx", "Plan: Premium"),
    ("What is the payload of the Atlas Arm Pro?", "product_catalog.csv", "HX-200"),
    ("How fast must a lost laptop be reported?", "it_security_policy.docx", "within 1 hour"),
])
def test_hybrid_pipeline_ranks_evidence_first(retriever, question, document, evidence):
    result = retriever.retrieve(question, "default")
    assert result.sufficient
    final = result.final
    assert 1 <= len(final) <= retriever.settings.final_top_k
    assert final[0].document_name == document and evidence in final[0].content
    assert len({c.chunk_id for c in final}) == len(final)
    scores = [c.rerank_score for c in final]
    assert scores == sorted(scores, reverse=True)
    assert all(c.rrf_score is not None for c in final)


@pytest.mark.integration
@pytest.mark.models
def test_insufficient_context_is_detected_and_retried(retriever):
    result = retriever.retrieve("What is the boiling point of tungsten?", "default")
    assert not result.sufficient
    assert [a.strategy for a in result.attempts] == ["initial", "wider_net"]


@pytest.mark.integration
@pytest.mark.models
def test_access_control_and_document_filter(retriever, corpus):
    from app.retrieval.hybrid import RetrievalOptions

    assert retriever.retrieve("probation period", "someone_else").final == []
    opts = RetrievalOptions.from_settings(
        retriever.settings, document_ids=[corpus["remote_work_policy_2025.docx"]])
    final = retriever.retrieve("How many remote days per week?", "default", opts).final
    assert final and {c.document_name for c in final} == {"remote_work_policy_2025.docx"}


@pytest.mark.integration
@pytest.mark.models
def test_compression_is_extractive_and_keeps_the_answer(retriever):
    from app.core.text import split_sentences
    from app.retrieval.compression import ContextCompressor

    settings = retriever.settings.model_copy(update={"compression_min_words": 30})
    question = "How long is paid parental leave for the primary caregiver?"
    final = retriever.retrieve(question, "default").final
    stats = ContextCompressor(settings).compress(question, final)
    assert stats["words_after"] <= stats["words_before"]
    target = next(c for c in final if "16 weeks" in c.content)
    assert "16 weeks" in target.context_text
    for sentence in split_sentences(target.context_text.replace("[...]", "\n")):
        assert sentence in target.content
