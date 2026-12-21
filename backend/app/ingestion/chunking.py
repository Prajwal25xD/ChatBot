"""Structure-aware chunking.

Chunks are packed from whole sentences (or whole table rows), never cut
mid-sentence, break at section headings, and carry their page number and
heading. Sizes are measured in words.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from app.core.text import split_sentences, word_count
from app.ingestion.parsers import Block


@dataclass
class Chunk:
    index: int
    content: str
    page_number: int | None
    section_heading: str | None
    token_count: int
    content_hash: str
    metadata: dict = field(default_factory=dict)

    @property
    def embedding_text(self) -> str:
        """Text that gets embedded: the heading gives short chunks their topic."""
        if self.section_heading and not self.content.startswith(self.section_heading):
            return f"{self.section_heading}\n{self.content}"
        return self.content


@dataclass
class _Unit:
    text: str
    words: int
    page: int | None
    is_row: bool


def _hard_split(text: str, limit: int) -> list[str]:
    tokens = text.split()
    return [" ".join(tokens[i : i + limit]) for i in range(0, len(tokens), limit)]


def _units(block: Block, limit: int) -> list[_Unit]:
    pieces = block.text.split("\n") if block.kind == "table" else split_sentences(block.text)
    units: list[_Unit] = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        # A single sentence/row longer than a whole chunk has to be cut.
        for part in _hard_split(piece, limit) if word_count(piece) > limit else [piece]:
            units.append(_Unit(part, word_count(part), block.page, block.kind == "table"))
    return units


def chunk_blocks(blocks: list[Block], chunk_size: int = 220, chunk_overlap: int = 40) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    chunk_overlap = max(0, min(chunk_overlap, chunk_size // 2))
    min_section_words = max(1, chunk_size // 5)

    chunks: list[Chunk] = []
    current: list[_Unit] = []
    heading: str | None = None  # heading the current chunk started under
    carried = 0  # leading units in `current` that are overlap from the previous chunk

    def emit() -> None:
        nonlocal current, carried
        fresh = current[carried:]
        if not fresh:
            current, carried = [], 0
            return
        separator = "\n" if all(u.is_row for u in current) else " "
        content = separator.join(u.text for u in current).strip()
        pages = [u.page for u in current if u.page is not None]
        text_for_hash = f"{heading or ''}\n{content}"
        chunks.append(
            Chunk(
                index=len(chunks),
                content=content,
                page_number=pages[0] if pages else None,
                section_heading=heading,
                token_count=word_count(content),
                content_hash=hashlib.sha256(text_for_hash.encode("utf-8")).hexdigest(),
                metadata={
                    "page_end": pages[-1] if pages else None,
                    "is_table": all(u.is_row for u in current),
                },
            )
        )
        # Seed the next chunk with trailing sentences (not table rows) as overlap.
        tail: list[_Unit] = []
        total = 0
        for unit in reversed(current):
            if unit.is_row or total + unit.words > chunk_overlap:
                break
            tail.insert(0, unit)
            total += unit.words
        current, carried = tail, len(tail)

    def size() -> int:
        return sum(u.words for u in current)

    latest_heading: str | None = None
    for block in blocks:
        if block.kind == "heading":
            latest_heading = block.text
            fresh_words = sum(u.words for u in current[carried:])
            if fresh_words >= min_section_words:
                # Close the running chunk at the section boundary.
                emit()
                current, carried = [], 0  # no overlap across sections
            elif fresh_words:
                # The running section is tiny: merge the next section into it and
                # keep the new heading inline so its text is not lost.
                current.append(_Unit(block.text + ":", word_count(block.text), block.page, False))
            else:
                current, carried = [], 0
            continue
        for unit in _units(block, chunk_size):
            if current[carried:] and (
                size() + unit.words > chunk_size or current[-1].is_row != unit.is_row
            ):
                emit()
                if unit.is_row:
                    current, carried = [], 0
            if not current[carried:]:
                heading = latest_heading
            current.append(unit)
    emit()
    return chunks
