"""Claim extraction: split an answer into individually checkable statements.

Deterministic on purpose. Using the generator LLM to decompose its own answer
would let it rephrase (and quietly repair) what it actually said.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.core.text import content_words, split_sentences

CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_META = re.compile(
    r"^(here (is|are)|below (is|are)|in summary|to summari[sz]e|overall|based on (the|these)|"
    r"according to the (sources|documents)[,:]?$|i hope|let me know|please note that the sources)", re.I)
_NOT_COVERED = re.compile(
    r"(not|n't|no) .{0,40}(mention|state|specif|provide|cover|contain|find|found|available|information)|"
    r"(documents|sources) (conflict|disagree|differ)|conflicting information", re.I)


@dataclass
class Claim:
    index: int
    text: str  # statement without citation markers or markdown
    raw: str  # exactly as it appears in the answer
    citations: list[int] = field(default_factory=list)  # 1-based source numbers
    is_factual: bool = True


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s{2,}", " ", CITATION.sub("", text))).strip()


def _citations(text: str) -> list[int]:
    found: list[int] = []
    for group in CITATION.findall(text):
        for part in re.split(r"[,;]", group):
            number = int(part)
            if number not in found:
                found.append(number)
    return found


def extract_claims(answer: str) -> list[Claim]:
    # "Fact. [1]" -> "Fact [1]." so the marker stays with its sentence.
    text = re.sub(r"([.!?])\s*((?:\[\d+(?:\s*[,;]\s*\d+)*\]\s*)+)", lambda m: f" {m.group(2).strip()}{m.group(1)} ", answer)
    claims: list[Claim] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        for sentence in split_sentences(line):
            raw = sentence.strip()
            clean = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s+", "", raw)  # bullets / numbering
            clean = re.sub(r"[*_`#]+", "", clean)  # markdown emphasis
            statement = strip_citations(clean)
            if not statement:
                continue
            factual = not (
                statement.endswith("?") or statement.endswith(":")
                or _META.search(statement) or _NOT_COVERED.search(statement)
                or len(content_words(statement)) < 2
            )
            claims.append(Claim(len(claims), statement, raw, _citations(raw), factual))
    return claims
