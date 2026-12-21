"""Text cleaning and normalisation applied to parsed blocks before chunking."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from app.ingestion.parsers import Block

_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}
_PUNCT = {"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "\u00a0": " ", "•": "-"}
_PAGE_NUMBER = re.compile(r"^(page\s+)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.I)


def clean_text(text: str, keep_newlines: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text)
    for src, dst in {**_LIGATURES, **_PUNCT}.items():
        text = text.replace(src, dst)
    # Drop control characters except newline/tab.
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    if keep_newlines:
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
        return "\n".join(line for line in lines if line)
    return re.sub(r"\s+", " ", text).strip()


def clean_blocks(blocks: list[Block]) -> list[Block]:
    """Normalises whitespace, drops page numbers and repeated headers/footers."""
    cleaned: list[Block] = []
    for block in blocks:
        text = clean_text(block.text, keep_newlines=block.kind == "table")
        if not text or _PAGE_NUMBER.match(text):
            continue
        cleaned.append(Block(text, block.kind, block.page))

    # A short line repeated on most pages is a running header/footer.
    pages = {b.page for b in cleaned if b.page is not None}
    if len(pages) >= 3:
        seen: Counter[str] = Counter()
        for page in pages:
            for text in {b.text for b in cleaned if b.page == page and len(b.text) <= 80}:
                seen[text] += 1
        boilerplate = {text for text, n in seen.items() if n >= max(3, 0.6 * len(pages))}
        cleaned = [b for b in cleaned if b.text not in boilerplate]
    return cleaned
