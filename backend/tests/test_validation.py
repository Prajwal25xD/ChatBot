"""Validator and correction loop, run against the real NLI + reranker models.
The generator is scripted (FakeLLM) so each failure mode can be injected exactly."""
import pytest

from app.correction.corrector import AnswerCorrector, repair_citations
from app.generation.generator import NOT_FOUND, AnswerGenerator
from app.retrieval.types import RetrievedChunk
from app.validation.claims import extract_claims
from app.validation.confidence import compute_confidence
from tests.test_query_and_generation import FakeLLM


def chunk(n, text, name="employee_handbook.pdf", heading=None, doc="d1", date="2026-01-01", score=0.9):
    return RetrievedChunk(chunk_id=f"c{n}", document_id=doc, document_name=name, doc_type="pdf",
                          version_number=1, version_created_at=f"{date}T00:00:00", chunk_index=n,
                          content=text, page_number=n, section_heading=heading, rerank_score=score)


LEAVE = chunk(1, "Full-time employees receive 24 days of paid annual leave per calendar year. "
                 "Leave accrues at 2 days per month. Employees may carry over a maximum of 5 unused "
                 "leave days into the next year; carried-over days expire on March 31.", heading="Annual Leave")
SICK = chunk(2, "Employees are entitled to 10 days of paid sick leave per year. A medical certificate "
                "is required for any absence longer than 2 consecutive working days. Unused sick leave "
                "does not carry over and is not paid out.", heading="Sick Leave")
CATALOG = chunk(3, "sku: MR-10; product: Courier Bot; unit_price_usd: 9400; warranty_months: 12\n"
                   "sku: MR-20; product: Courier Bot XL; unit_price_usd: 14250; warranty_months: 18",
                name="product_catalog.csv", doc="d2")
CHUNKS = [LEAVE, SICK, CATALOG]
Q = "How many days of annual leave do employees get, and can unused days be carried over?"


# ---------------------------------------------------------------------- unit
def test_claim_extraction_splits_and_keeps_citations():
    claims = extract_claims("Here is what I found:\n- Leave is **24 days** per year [1].\n"
                            "- Up to 5 days carry over. [1][2]\nIs there anything else?")
    assert [c.is_factual for c in claims] == [False, True, True, False]
    assert claims[1].text == "Leave is 24 days per year." and claims[1].citations == [1]
    assert claims[2].citations == [1, 2] and "[" not in claims[2].text


@pytest.fixture(scope="module")
def validator():
    from app.validation.validator import AnswerValidator

    return AnswerValidator()  # no LLM judge: NLI + deterministic checks only


def types(report):
    return [e.type for e in report.errors]


pytestmark = pytest.mark.models


# --------------------------------------------------------- claim verification
def test_supported_answer_passes(validator):
    report = validator.validate(
        Q, "Full-time employees receive 24 days of paid annual leave per year [1]. "
           "They may carry over a maximum of 5 unused days into the next year [1].", CHUNKS)
    assert report.passed and report.errors == []
    assert report.scores["faithfulness"] == 1.0 and report.scores["citation_accuracy"] == 1.0
    assert all(c.verdict == "supported" and c.best_source == 1 for c in report.claims)
    confidence = compute_confidence(report, CHUNKS)
    assert confidence["label"] == "high" and confidence["components"]["evidence_coverage"] == 1.0


def test_wrong_number_is_flagged(validator):
    report = validator.validate(Q, "Full-time employees receive 30 days of paid annual leave per year [1].", CHUNKS)
    assert not report.passed and types(report) == ["incorrect_numerical_values"]
    assert report.claims[0].numbers_not_in_evidence == ["30"]
    assert compute_confidence(report, CHUNKS)["score"] <= 0.30


def test_number_from_the_wrong_row_is_flagged(validator):
    # 12 months exists in the table, but on the Courier Bot row, not the XL row.
    report = validator.validate("What is the warranty of the Courier Bot XL?",
                                "The Courier Bot XL has a warranty of 12 months [3].", CHUNKS)
    assert not report.passed
    good = validator.validate("What is the warranty of the Courier Bot XL?",
                              "The Courier Bot XL has a warranty of 18 months [3].", CHUNKS)
    assert good.passed, good.errors


def test_contradicted_statement_is_flagged(validator):
    report = validator.validate("Does unused sick leave carry over?",
                                "Unused sick leave carries over to the next year and is paid out [2].", CHUNKS)
    assert not report.passed and types(report) == ["incorrect_factual_statement"]
    assert report.claims[0].verdict == "contradicted" and report.claims[0].best_source == 2


def test_hallucination_is_flagged(validator):
    report = validator.validate(
        Q, "Full-time employees receive 24 days of paid annual leave per year [1]. "
           "Helios Dynamics also offers free gym memberships to all staff [1].", CHUNKS)
    assert not report.passed and types(report) == ["hallucination"]
    assert report.errors[0].claim_index == 1 and report.scores["faithfulness"] == 0.5


def test_wrong_and_missing_citations_are_flagged_and_repaired(validator):
    answer = ("Full-time employees receive 24 days of paid annual leave per year [2]. "
              "Employees are entitled to 10 days of paid sick leave per year.")
    report = validator.validate("How much annual and sick leave do employees get?", answer, CHUNKS)
    assert not report.passed and types(report) == ["incorrect_citation", "incorrect_citation"]
    assert [c.citation_status for c in report.claims] == ["wrong", "missing"]
    fixed = repair_citations(answer, report)
    assert fixed == ("Full-time employees receive 24 days of paid annual leave per year [1]. "
                     "Employees are entitled to 10 days of paid sick leave per year [2].")
    assert validator.validate("How much annual and sick leave do employees get?", fixed, CHUNKS).passed


def test_irrelevant_answer_is_flagged(validator):
    report = validator.validate("What is the minimum password length?",
                                "Employees are entitled to 10 days of paid sick leave per year [2].", CHUNKS)
    assert not report.passed and "irrelevant_response" in types(report)


def test_abstention_is_valid_and_has_no_confidence(validator):
    report = validator.validate("What is the dress code?", NOT_FOUND, CHUNKS)
    assert report.passed and report.abstained
    assert compute_confidence(report, CHUNKS)["score"] is None


# ---------------------------------------------------------- source conflicts
OLD = chunk(1, "Employees who have completed their probation period may work remotely up to 2 days per week.",
            name="remote_work_policy_2023.txt", doc="old", date="2023-01-01")
NEW = chunk(2, "Employees who have completed their probation period may work remotely up to 3 days per week.",
            name="remote_work_policy_2025.docx", doc="new", date="2025-03-01")


def test_undisclosed_source_conflict_is_flagged(validator):
    report = validator.validate("How many days per week can employees work remotely?",
                                "Employees may work remotely up to 3 days per week [2].", [OLD, NEW])
    assert not report.passed and "contradictory_information" in types(report)
    conflict = report.conflicts[0]
    assert {conflict["source_a"]["document"], conflict["source_b"]["document"]} == {
        "remote_work_policy_2023.txt", "remote_work_policy_2025.docx"}
    assert conflict["more_recent_upload"] == "remote_work_policy_2025.docx"
    assert not conflict["disclosed_in_answer"]


def test_disclosed_source_conflict_passes_with_capped_confidence(validator):
    report = validator.validate(
        "How many days per week can employees work remotely?",
        "The documents conflict. The 2023 policy says employees may work remotely up to 2 days per week [1]. "
        "The 2025 policy says employees may work remotely up to 3 days per week [2].", [OLD, NEW])
    assert report.passed, report.errors
    assert report.conflicts and report.conflicts[0]["disclosed_in_answer"]
    assert compute_confidence(report, [OLD, NEW])["score"] <= 0.60


# ------------------------------------------------------------ correction loop
def corrector(validator, *replies, **settings):
    cfg = validator.settings.model_copy(update=settings)
    return AnswerCorrector(AnswerGenerator(llm=FakeLLM(*replies), settings=cfg), validator, cfg)


def test_correct_answer_needs_no_correction(validator):
    out = corrector(validator).run(Q, "Full-time employees receive 24 days of paid annual leave per year [1].", CHUNKS)
    assert out.status == "verified" and out.correction_attempts == 0


def test_citation_errors_are_repaired_without_an_llm_call(validator):
    out = corrector(validator).run(  # FakeLLM has no replies: any LLM call would raise
        Q, "Full-time employees receive 24 days of paid annual leave per year [2].", CHUNKS)
    assert out.status == "corrected" and out.attempts[1].actions == ["citation_repair"]
    assert out.answer.endswith("per year [1].") and out.report.passed


def test_wrong_number_is_corrected_by_revision_and_revalidated(validator):
    out = corrector(validator, "Full-time employees receive 24 days of paid annual leave per year [1].").run(
        Q, "Full-time employees receive 30 days of paid annual leave per year [1].", CHUNKS)
    assert out.status == "corrected" and out.correction_attempts == 1
    assert out.attempts[0].report.errors[0].type == "incorrect_numerical_values"
    assert "llm_revision" in out.attempts[1].actions and out.report.passed and "24 days" in out.answer


def test_additional_retrieval_supplies_missing_evidence(validator):
    parental = chunk(9, "Primary caregivers receive 16 weeks of fully paid parental leave.", heading="Parental Leave")
    searched = []

    def retrieve_more(claim):
        searched.append(claim)
        return [parental.copy()]

    bad = "Primary caregivers receive 16 weeks of fully paid parental leave [1]."
    out = corrector(validator, "Primary caregivers receive 16 weeks of fully paid parental leave [4].").run(
        "How long is parental leave for primary caregivers?", bad, CHUNKS, retrieve_more=retrieve_more)
    assert searched and out.attempts[1].actions == ["additional_retrieval(+1)", "llm_revision"]
    assert out.status == "corrected" and len(out.chunks) == 4 and out.report.passed


def test_persistent_failure_returns_transparent_insufficient_evidence(validator):
    bad = ("Full-time employees receive 24 days of paid annual leave per year [1]. "
           "Helios Dynamics also offers free gym memberships to all staff [1].")
    out = corrector(validator, bad, bad, max_correction_attempts=2).run(Q, bad, CHUNKS)
    assert out.status == "insufficient_evidence" and out.correction_attempts == 2
    assert not out.report.passed
    assert out.answer.startswith("I could not produce an answer that is fully supported")
    assert "24 days of paid annual leave" in out.answer and "gym" not in out.answer


def test_revision_that_abstains_is_reported_as_insufficient(validator):
    out = corrector(validator, NOT_FOUND).run(
        "Does Helios offer gym memberships?", "Helios Dynamics offers free gym memberships to all staff [1].", CHUNKS)
    assert out.status == "insufficient_evidence" and out.answer == NOT_FOUND


# ------------------------------------------------- completeness (LLM judge)
def test_completeness_findings_must_be_quote_verified():
    from app.validation.validator import AnswerValidator

    judge = FakeLLM({"missing": [
        {"source": 1, "quote": "Employees may carry over a maximum of 5 unused leave days"},  # real + asked
        {"source": 1, "quote": "Employees may carry over a maximum of 9 unused leave days"},  # fabricated
        {"source": 2, "quote": "A medical certificate is required"},                          # not asked
    ]})
    report = AnswerValidator(judge=judge).validate(
        Q, "Full-time employees receive 24 days of paid annual leave per year [1].", CHUNKS)
    missing = [e for e in report.errors if e.type == "missing_information"]
    assert len(missing) == 1 and "maximum of 5" in missing[0].message
    assert report.passed and missing[0].severity == "warning"  # faithful, but flagged incomplete


def test_table_row_claim_is_not_contradicted_by_a_neighbouring_row(validator):
    table = chunk(1, "Data Class: Internal; Examples: Meeting notes, wikis; Retention: 3 years\n"
                     "Data Class: Confidential; Examples: Customer contracts; Retention: 7 years",
                  name="it_security_policy.docx", heading="Incident Response")
    report = validator.validate("How long is Confidential data retained?",
                                "Confidential data is retained for 7 years [1].", [table])
    assert report.passed, report.errors
    wrong = validator.validate("How long is Confidential data retained?",
                               "Confidential data is retained for 3 years [1].", [table])
    assert not wrong.passed


def test_passing_draft_is_never_labelled_corrected(validator):
    from app.validation.validator import AnswerValidator

    judge = FakeLLM({"missing": [{"source": 1, "quote": "Employees may carry over a maximum of 5 unused leave days"}]})
    checked = AnswerValidator(judge=judge)
    out = AnswerCorrector(AnswerGenerator(llm=FakeLLM()), checked).run(
        Q, "Full-time employees receive 24 days of paid annual leave per year [1].", CHUNKS)
    assert out.status == "verified" and out.correction_attempts == 0 and out.report.warnings


def test_conflict_is_found_when_claims_mention_dates(validator):
    report = validator.validate(
        "How many days per week can I work remotely?",
        "Under the policy effective January 1, 2023, employees may work remotely up to 2 days per week [1].\n"
        "Under the policy effective March 1, 2025, employees may work remotely up to 3 days per week [2].",
        [chunk(1, "Effective date: January 1, 2023. " + OLD.content, name=OLD.document_name, doc="old", date="2023-01-01"),
         chunk(2, "Effective date: March 1, 2025. " + NEW.content, name=NEW.document_name, doc="new", date="2025-03-01")])
    assert report.passed, report.errors
    assert report.conflicts and report.conflicts[0]["disclosed_in_answer"]
