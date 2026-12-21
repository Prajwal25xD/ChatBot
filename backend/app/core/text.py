"""Small, dependency-free text utilities shared across modules."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or but if then else of in on at to for from by with without about as into
    is are was were be been being am do does did doing have has had having it its this that
    these those there here i you he she we they me him her us them my your his our their
    what which who whom whose when where why how can could should would may might must shall
    will not no nor so than too very just also only any all each both more most some such
    own same other over under again further once per via tell give show please explain
    describe according document documents""".split()
)

_ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof sr jr st vs etc inc ltd co corp no fig sec art approx dept est "
    "e.g i.e u.s u.k".split()
)
# Candidate boundary: . ! ? (plus closing quotes/brackets), whitespace, then
# something that can start a sentence.
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_WORD = re.compile(r"[A-Za-z0-9]+(?:[.'\-][A-Za-z0-9]+)*")
_NUMBER = re.compile(r"(?<![A-Za-z0-9])[-+]?\$?\d[\d,]*(?:\.\d+)?%?")


def _ends_with_abbreviation(piece: str) -> bool:
    if not piece.endswith("."):
        return False
    last = piece.split()[-1].rstrip(".").lstrip("(\"'[").lower()
    # Known abbreviation, a single initial ("J."), or a list marker ("1.").
    return last in _ABBREVIATIONS or (len(last) == 1 and last.isalpha()) or (
        last.isdigit() and len(piece.split()) == 1
    )


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for line in re.split(r"\n+", text):
        line = line.strip()
        if not line:
            continue
        buffer = ""
        for piece in _SENTENCE_END.split(line):
            piece = piece.strip()
            if not piece:
                continue
            buffer = f"{buffer} {piece}" if buffer else piece
            if not _ends_with_abbreviation(buffer):
                sentences.append(buffer)
                buffer = ""
        if buffer:
            sentences.append(buffer)
    return sentences


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def word_count(text: str) -> int:
    return len(text.split())


def content_words(text: str) -> list[str]:
    """Lower-cased words minus stopwords, lightly stemmed so 'employees' ~ 'employee'."""
    return [stem(w) for w in words(text) if w not in STOPWORDS and len(w) > 1]


def stem(word: str) -> str:
    for suffix in ("ies", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "fifteen": "15", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "ninety": "90", "hundred": "100", "thousand": "1000",
}


def extract_numbers(text: str, include_words: bool = False) -> set[str]:
    """Canonical numeric tokens in `text`: '1,200.50' -> '1200.5', '$40' -> '40', '15%' -> '15'.

    With include_words=True, spelled-out numbers ('thirty') are included too;
    use that for the evidence side so 'thirty days' supports '30 days'.
    """
    found: set[str] = set()
    for raw in _NUMBER.findall(text):
        token = raw.strip("+$%").replace(",", "").replace("$", "")
        if not any(ch.isdigit() for ch in token):
            continue
        negative = token.startswith("-")
        token = token.lstrip("-")
        if "." in token:
            token = token.rstrip("0").rstrip(".")
        token = token.lstrip("0") or "0"
        if token.startswith("."):
            token = "0" + token
        found.add(("-" if negative else "") + token)
    if include_words:
        for w in words(text):
            if w in _NUMBER_WORDS:
                found.add(_NUMBER_WORDS[w])
    return found


def normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%$. ]+", " ", text.lower())).strip()


def truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"
