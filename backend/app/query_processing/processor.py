"""Query understanding.

Turns the raw user message into a retrieval-friendly query: intent, spelling
fixes, abbreviation expansion, coreference resolution against the chat
history, keywords/entities and (for compound questions) sub-queries.

The user's original text is never modified - it is carried alongside the
rewritten query and is what the UI shows.

Two layers: deterministic rules that always run, and one LLM call that
refines them. If the LLM is unavailable or returns something unusable the
rules' output is used as-is.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass, field

from app.core.config import Settings, get_settings
from app.core.logging import get_logger, log_event
from app.core.text import STOPWORDS, content_words, words
from app.generation.llm import LLMClient, LLMError, chat_json, get_llm

logger = get_logger(__name__)

# Domain abbreviations expanded in the search query. Extend freely.
ABBREVIATIONS = {
    "pto": "paid time off", "mfa": "multi-factor authentication", "2fa": "two-factor authentication",
    "sla": "service level agreement", "vpn": "virtual private network", "hr": "human resources",
    "ciso": "chief information security officer", "soc": "security operations centre",
    "wfh": "work from home", "kpi": "key performance indicator", "eta": "estimated time of arrival",
    "faq": "frequently asked questions", "q1": "first quarter", "q2": "second quarter",
    "q3": "third quarter", "q4": "fourth quarter", "yoy": "year over year",
}
_CHITCHAT = re.compile(
    r"^\s*(hi|hello|hey|good (morning|afternoon|evening)|thanks?|thank you|thx|ok(ay)?|bye|"
    r"goodbye|cool|great|nice|who are you|what can you do|how are you)[\s!.?]*$", re.I)
_PRONOUNS = re.compile(r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her|there|"
                       r"same|former|latter|one)\b", re.I)

SYSTEM_PROMPT = """You prepare user questions for a document search engine. You do NOT answer questions.

Return one JSON object with exactly these keys:
- "intent": "question" (asks for information), "chitchat" (greeting/thanks/small talk) or "instruction" (asks to reformat or summarise the previous answer)
- "standalone_query": the user's latest message rewritten as ONE self-contained search query. Fix spelling mistakes, expand abbreviations, and replace pronouns or references ("it", "that policy", "the second one") with what they refer to in the conversation. Keep every specific term, number, name and identifier exactly. Do not add facts, guesses or answers.
- "keywords": up to 8 important search terms from the query
- "entities": named things mentioned (products, people, organisations, documents, ids, dates); [] if none
- "sub_queries": if the message asks two or more DIFFERENT things, list each as its own self-contained query (max 3); otherwise []"""


@dataclass
class ProcessedQuery:
    original: str
    search_query: str
    intent: str = "question"  # question | chitchat | instruction
    keywords: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    sub_queries: list[str] = field(default_factory=list)
    expanded_abbreviations: dict[str, str] = field(default_factory=dict)
    rewritten: bool = False
    method: str = "rules"  # rules | llm

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def retrieval_queries(self) -> list[str]:
        return self.sub_queries or [self.search_query]


class QueryProcessor:
    def __init__(self, llm: LLMClient | None = None, settings: Settings | None = None,
                 use_llm: bool = True) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or (get_llm() if use_llm else None)

    # ------------------------------------------------------------------ rules
    def _rules(self, query: str) -> ProcessedQuery:
        text = re.sub(r"\s+", " ", query).strip()
        if _CHITCHAT.match(text):
            return ProcessedQuery(original=query, search_query=text, intent="chitchat")
        expanded = {w: ABBREVIATIONS[w] for w in dict.fromkeys(words(text)) if w in ABBREVIATIONS}
        search = text
        for abbr, full in expanded.items():
            search = re.sub(rf"\b{re.escape(abbr)}\b", f"{abbr} ({full})", search, count=1, flags=re.I)
        keywords = list(dict.fromkeys(
            w for w in words(text) if w not in STOPWORDS and len(w) > 1))[:8]
        entities = list(dict.fromkeys(
            re.findall(r"\b(?:[A-Z]{2,}[-\d]*\d*|[A-Z][a-z]+(?:\s[A-Z][a-z]+)+|[A-Z]+-\d+)\b", text)))
        return ProcessedQuery(original=query, search_query=search, keywords=keywords,
                              entities=entities, expanded_abbreviations=expanded,
                              rewritten=search != text)

    # -------------------------------------------------------------------- LLM
    def process(self, query: str, history: list[dict] | None = None) -> ProcessedQuery:
        """`history` is a list of {"role", "content"} for earlier turns, oldest first."""
        result = self._rules(query)
        if result.intent == "chitchat" or self.llm is None:
            return result
        history = (history or [])[-2 * self.settings.history_turns:]
        transcript = "\n".join(f"{m['role'].upper()}: {m['content'][:500]}" for m in history)
        user = (f"Conversation so far:\n{transcript or '(none)'}\n\n"
                f"Latest user message:\n{query}\n\nReturn the JSON object.")
        try:
            data = chat_json(self.llm, [{"role": "system", "content": SYSTEM_PROMPT},
                                        {"role": "user", "content": user}], max_tokens=350)
        except LLMError as exc:
            log_event(logger, "query_processing_fallback", reason=str(exc))
            return result

        standalone = str(data.get("standalone_query") or "").strip()
        if standalone and self._rewrite_is_safe(query, standalone, has_history=bool(history)):
            # Re-apply the abbreviation table in case the model dropped an expansion.
            for abbr, full in result.expanded_abbreviations.items():
                if full.lower() not in standalone.lower():
                    standalone = re.sub(rf"\b{re.escape(abbr)}\b", f"{abbr} ({full})", standalone,
                                        count=1, flags=re.I)
            result.rewritten = standalone.lower() != re.sub(r"\s+", " ", query).strip().lower()
            result.search_query = standalone
        intent = str(data.get("intent") or "").lower()
        if intent in ("question", "chitchat", "instruction"):
            # Only trust "chitchat" for short messages; a real question must still be searched.
            result.intent = intent if intent != "chitchat" or len(content_words(query)) <= 3 else "question"
        result.keywords = _clean_list(data.get("keywords"), 8) or result.keywords
        result.entities = _clean_list(data.get("entities"), 8) or result.entities
        subs = [s for s in _clean_list(data.get("sub_queries"), self.settings.max_subqueries)
                if len(content_words(s)) >= 2]
        result.sub_queries = subs if len(subs) >= 2 else []
        result.method = "llm"
        return result

    @staticmethod
    def _rewrite_is_safe(original: str, rewritten: str, has_history: bool) -> bool:
        """Rejects rewrites that drifted away from what the user asked."""
        if len(rewritten) > max(400, 4 * len(original)):
            return False
        original_terms, new_terms = set(content_words(original)), set(content_words(rewritten))
        if not original_terms:
            return has_history
        # Tolerate spelling fixes: a term counts as kept if a close match survives.
        kept = sum(1 for t in original_terms
                   if t in new_terms or difflib.get_close_matches(t, new_terms, n=1, cutoff=0.75))
        share = kept / len(original_terms)
        # With history, pronoun-heavy follow-ups ("what about it?") legitimately change a lot.
        return share >= (0.3 if has_history and _PRONOUNS.search(original) else 0.6)

    def expand(self, query: str) -> list[str]:
        """Alternative phrasings for adaptive retrieval. Empty list when no LLM."""
        if self.llm is None:
            return []
        prompt = ("Rewrite the search query below in 2 different ways that might match how a "
                  "document words the same topic (synonyms, more formal wording). Do not answer "
                  'it and do not add facts. Return JSON: {"alternatives": ["...", "..."]}\n\n'
                  f"Query: {query}")
        try:
            data = chat_json(self.llm, [{"role": "user", "content": prompt}], max_tokens=200)
        except LLMError:
            return []
        return [a for a in _clean_list(data.get("alternatives"), 3) if a.lower() != query.lower()]


def _clean_list(value, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    out = [str(v).strip() for v in value if isinstance(v, (str, int, float)) and str(v).strip()]
    return list(dict.fromkeys(out))[:limit]
