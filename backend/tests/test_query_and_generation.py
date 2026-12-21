import json

import pytest

from app.generation.generator import NOT_FOUND, AnswerGenerator, format_sources, is_abstention
from app.generation.llm import LLMError, parse_json
from app.query_processing.processor import QueryProcessor
from app.retrieval.types import RetrievedChunk


class FakeLLM:
    """Scripted stand-in used only to test control flow around the LLM."""
    provider, model = "fake", "fake"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)

    def is_available(self):
        return True


def chunk(text, name="doc.pdf", page=1, n=0):
    return RetrievedChunk(chunk_id=f"c{n}", document_id="d", document_name=name, doc_type="pdf",
                          version_number=1, version_created_at="2026-01-01T00:00:00", chunk_index=n,
                          content=text, page_number=page, section_heading="Leave")


# -------------------------------------------------------------------- unit
def test_rules_expand_abbreviations_and_keep_original():
    result = QueryProcessor(use_llm=False).process("Is MFA required for VPN access?")
    assert result.original == "Is MFA required for VPN access?"
    assert "multi-factor authentication" in result.search_query
    assert "virtual private network" in result.search_query
    assert result.intent == "question" and "mfa" in result.keywords


def test_rules_detect_chitchat_without_llm_call():
    llm = FakeLLM()
    assert QueryProcessor(llm=llm).process("Thanks!").intent == "chitchat"
    assert llm.calls == []


def test_llm_rewrite_resolves_reference_and_decomposes():
    llm = FakeLLM({"intent": "question",
                   "standalone_query": "How many sick leave days carry over to the next year?",
                   "keywords": ["sick leave", "carry over"], "entities": [], "sub_queries": []})
    history = [{"role": "user", "content": "How many sick leave days do I get?"},
               {"role": "assistant", "content": "10 days per year [1]."}]
    result = QueryProcessor(llm=llm).process("Do they carry over?", history)
    assert result.search_query == "How many sick leave days carry over to the next year?"
    assert result.original == "Do they carry over?" and result.rewritten and result.method == "llm"


def test_unsafe_rewrite_and_llm_failure_fall_back_to_rules():
    drifted = FakeLLM({"intent": "question", "standalone_query": "What is the capital of France?",
                       "keywords": [], "entities": [], "sub_queries": []})
    result = QueryProcessor(llm=drifted).process("How long is the probation period?")
    assert result.search_query == "How long is the probation period?"

    broken = QueryProcessor(llm=FakeLLM(LLMError("down"))).process("What is the PTO policy?")
    assert broken.method == "rules" and "paid time off" in broken.search_query


def test_parse_json_tolerates_fences_and_rejects_garbage():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
    with pytest.raises(LLMError):
        parse_json("no json here")


def test_abstention_detection():
    assert is_abstention(NOT_FOUND)
    assert is_abstention("The documents do not contain information about tungsten.")
    assert not is_abstention("Employees get 24 days of leave [1].")
    # Partial answer with a citation is not an abstention.
    assert not is_abstention("Leave is 24 days [1]. The carry-over date is not mentioned in the sources.")


def test_sources_are_numbered_with_metadata_and_revision_lists_problems():
    chunks = [chunk("Leave is 24 days.", n=0), chunk("Sick leave is 10 days.", "b.docx", None, 1)]
    text = format_sources(chunks)
    assert text.startswith("[1] (document: doc.pdf; page 1; section: Leave;")
    assert "[2] (document: b.docx; section: Leave;" in text

    llm = FakeLLM("Leave is 24 days [1].")
    AnswerGenerator(llm=llm).revise("How much leave?", chunks, "Leave is 30 days [1].",
                                    ['"Leave is 30 days" - the number 30 is not in the sources'])
    last = llm.calls[0][-1]["content"]
    assert "PROBLEMS FOUND" in last and "number 30" in last
    assert llm.calls[0][-2] == {"role": "assistant", "content": "Leave is 30 days [1]."}


# --------------------------------------------------------------- real LLM
@pytest.mark.llm
def test_real_llm_fixes_spelling_and_resolves_followup():
    processor = QueryProcessor()
    fixed = processor.process("waht is the anual leave entitlment?")
    assert "annual leave" in fixed.search_query.lower()
    assert fixed.original == "waht is the anual leave entitlment?"

    history = [{"role": "user", "content": "What is the price of the Courier Bot XL?"},
               {"role": "assistant", "content": "The Courier Bot XL costs $14,250 [1]."}]
    follow = processor.process("And how long is its warranty?", history)
    assert "courier bot xl" in follow.search_query.lower()
    assert "warranty" in follow.search_query.lower()


@pytest.mark.llm
def test_real_llm_answers_from_sources_with_citation_and_abstains():
    generator = AnswerGenerator()
    chunks = [chunk("Full-time employees receive 24 days of paid annual leave per calendar year.", n=0),
              chunk("Employees are entitled to 10 days of paid sick leave per year.", n=1)]
    result = generator.generate("How many days of annual leave do employees get?", chunks)
    assert "24" in result.answer and "[1]" in result.answer and not result.abstained

    missing = generator.generate("What is the dress code?", chunks)
    assert missing.abstained
