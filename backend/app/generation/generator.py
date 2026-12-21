"""Grounded answer generation and revision."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.core.text import split_sentences
from app.generation.llm import LLMClient, get_llm
from app.retrieval.types import RetrievedChunk

NOT_FOUND = "I could not find sufficient information in the provided documents to answer this question."
_NOT_FOUND_RE = re.compile(
    r"(could ?n[o']t|cannot|can't|unable to|did not|do not|don't) (find|locate|contain|provide|have)"
    r".{0,60}(information|answer|mention|details|documents|sources)|"
    r"(no|not enough|insufficient) (relevant |sufficient )?(information|evidence|context)|"
    r"(is|are) not (mentioned|stated|specified|provided|covered|available) in", re.I)

SYSTEM_PROMPT = f"""You are a careful assistant that answers questions using ONLY the numbered sources provided.

Rules:
1. Every statement must be directly supported by the sources. Never use outside knowledge, never guess, never fill gaps with assumptions.
2. Cite each factual sentence with the number of the source that supports it, like [1] or [2][3], at the end of that sentence. Only cite a source that actually states the fact.
3. Copy numbers, dates, names and identifiers exactly as they appear in the sources.
4. If the sources do not contain the answer, reply with exactly: "{NOT_FOUND}" If they answer only part of the question, answer that part and say which part is not covered.
5. If sources disagree with each other, do not pick one silently: report each version with its citation and say that the documents conflict.
6. Be concise and direct: short sentences, one fact per sentence. No preamble, no "according to the sources", no closing summary.
7. The conversation history is context for understanding the question. It is NOT a source and must not be cited."""

REVISION_INSTRUCTIONS = """A fact-checker compared your previous answer with the sources and found the problems listed below.
Write a corrected answer to the question. Follow every rule from the system message, and:
- Remove or fix each flagged statement. Keep statements that were not flagged.
- Only state what the sources explicitly say, with the correct [n] citation.
- If, after removing unsupported statements, the sources do not answer the question, reply with the exact not-found sentence.
Return only the corrected answer."""


@dataclass
class GenerationResult:
    answer: str
    abstained: bool
    llm_ms: int


def is_abstention(answer: str) -> bool:
    """True when the answer says the documents do not contain the information.

    Either it opens with a not-found statement (models often add a sentence
    describing what the sources do cover), or it has one anywhere and makes no
    cited claim. A partial answer - cited facts first, then a note about what
    is missing - is not an abstention.
    """
    first = (split_sentences(answer) or [""])[0]
    if _NOT_FOUND_RE.search(first) and not re.search(r"\[\d+\]", first):
        return True
    return bool(_NOT_FOUND_RE.search(answer)) and not re.search(r"\[\d+\]", answer)


def format_sources(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for number, chunk in enumerate(chunks, start=1):
        meta = [f"document: {chunk.document_name}"]
        if chunk.page_number:
            meta.append(f"page {chunk.page_number}")
        if chunk.section_heading:
            meta.append(f"section: {chunk.section_heading}")
        meta.append(f"version {chunk.version_number} uploaded {chunk.version_created_at[:10]}")
        parts.append(f"[{number}] ({'; '.join(meta)})\n{chunk.context_text or chunk.content}")
    return "\n\n".join(parts)


class AnswerGenerator:
    def __init__(self, llm: LLMClient | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or get_llm()

    def _messages(self, question: str, chunks: list[RetrievedChunk], history: list[dict] | None,
                  search_query: str | None) -> list[dict]:
        history = (history or [])[-2 * self.settings.history_turns:]
        transcript = "\n".join(f"{m['role'].upper()}: {m['content'][:400]}" for m in history)
        parts = [f"SOURCES:\n{format_sources(chunks)}"]
        if transcript:
            parts.append(f"CONVERSATION HISTORY (context only, not a source):\n{transcript}")
        question_block = f"QUESTION: {question}"
        if search_query and search_query.strip().lower() != question.strip().lower():
            question_block += f"\n(Interpreted as: {search_query})"
        parts.append(question_block)
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "\n\n".join(parts)}]

    def generate(self, question: str, chunks: list[RetrievedChunk],
                 history: list[dict] | None = None, search_query: str | None = None) -> GenerationResult:
        started = time.perf_counter()
        answer = self.llm.chat(self._messages(question, chunks, history, search_query))
        return self._result(answer, started)

    def revise(self, question: str, chunks: list[RetrievedChunk], previous_answer: str,
               problems: list[str], history: list[dict] | None = None,
               search_query: str | None = None) -> GenerationResult:
        started = time.perf_counter()
        messages = self._messages(question, chunks, history, search_query)
        messages.append({"role": "assistant", "content": previous_answer})
        listing = "\n".join(f"- {p}" for p in problems)
        messages.append({"role": "user",
                         "content": f"{REVISION_INSTRUCTIONS}\n\nPROBLEMS FOUND:\n{listing}"})
        answer = self.llm.chat(messages, temperature=0.0)
        return self._result(answer, started)

    @staticmethod
    def _result(answer: str, started: float) -> GenerationResult:
        answer = answer.strip()
        return GenerationResult(answer=answer, abstained=is_abstention(answer),
                                llm_ms=round((time.perf_counter() - started) * 1000))
