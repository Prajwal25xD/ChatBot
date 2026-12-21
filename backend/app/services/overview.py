"""Whole-document overview requests ("explain this document", "summarise the pdf").

Similarity search cannot answer these: no single passage matches the question.
Instead, chunks are sampled evenly across the document, summarised, and every
sentence is checked; unsupported sentences are removed, not rewritten.
"""
from __future__ import annotations

import difflib
import re

from app.core.text import words
from app.database import documents_repo
from app.database.connection import get_conn
from app.retrieval.types import RetrievedChunk
from app.retrieval.vector import CHUNK_SCOPE, CHUNK_SELECT

_ASK = re.compile(r"summar|overview|explain|describe|outline|gist|about|key points|main (points|topics|ideas)|"
                  r"tell me|cover|contain", re.I)
_DOC_WORDS = ("document", "documents", "doc", "docs", "file", "files", "pdf", "notes")
_FILLER = frozenset(
    "a an the this that these those my our uploaded me us please can could you u i we of in on from "
    "to is are it what whats does do give tell explain explanation summarize summarise summary "
    "overview describe outline gist about key main points topics ideas cover covers contain contains "
    "all whole entire complete full every page pages section sections content contents everything "
    "need want would like now also for brief briefly short shortly some detail detailed simple simply words".split())

PROMPT = ("Summarise what these sources cover. Write 3 to 5 short sentences, one fact per sentence, "
          "staying close to the wording of the sources, each with its citation.")
TERMS_PROMPT = ("List the most important terms defined or explained in these sources. Write 3 to 6 short "
                "sentences in the form 'Term is ...', one term per sentence, staying close to the wording "
                "of the sources, each with its citation.")


_WHOLE = re.compile(r"\b(entire|whole|complete|full|all( of)?)\b.{0,30}\b(document|doc|file|pdf|notes)s?\b|"
                    r"\b(document|pdf|file|notes)\b.{0,15}\b(entirely|completely|in full)\b", re.I)
_WHY = re.compile(r"why .{0,60}(not possible|can ?n?o?'?t|cannot|could ?n[o']t|unable|insufficient)|"
                  r"why (can't|cant|cannot) (you|u)\b", re.I)
WHY_REPLY = (
    "That is a limit of how I read, not of your file. For a specific question I only search for the few "
    "passages that match it, so I never see the whole document at once, and anything I cannot support "
    "from those passages is withheld. To cover everything, ask: \"Summarize the entire PDF\".")


def is_why_question(question: str) -> bool:
    """A question about why the assistant could not answer."""
    return bool(_WHY.search(question)) and len(question) < 400


def is_overview_request(question: str) -> bool:
    """A request to summarise a document as a whole, or nothing but a generic
    request about it ("explain this file")."""
    # Join punctuation typos inside words ("docu,ent" -> "docuent") before fuzzy matching.
    text = re.sub(r"(?<=[A-Za-z])[^A-Za-z0-9\s]+(?=[A-Za-z])", "", question)
    if re.search(r"summar|overview|important (terms|points|topics)|key (terms|points)", text, re.I) \
            and _WHOLE.search(text):
        return True
    tokens = words(text)
    refers = [t for t in tokens if difflib.get_close_matches(t, _DOC_WORDS, n=1, cutoff=0.8)]
    if not refers or not _ASK.search(text):
        return False
    return all(t in _FILLER or t in refers for t in tokens)


def wants_terms(question: str) -> bool:
    return bool(re.search(r"\bterms|terminology|glossary|definitions", question, re.I))


def sample_chunks(user: str, question: str, document_ids: list[str] | None,
                  limit: int) -> tuple[list[RetrievedChunk], int]:
    """(evenly spaced chunks, total chunks). Without a selection, a singular
    request means the most recently updated document."""
    with get_conn() as conn:
        if not document_ids and not re.search(r"\b(documents|docs|files|all)\b", question, re.I):
            ready = [d for d in documents_repo.list_documents(conn, user) if d["status"] == "ready"]
            document_ids = [str(ready[0]["id"])] if ready else None
        rows = conn.execute(
            f"SELECT {CHUNK_SELECT} FROM document_chunks c {CHUNK_SCOPE} "
            "ORDER BY d.filename, c.chunk_index",
            {"user": user, "docs": document_ids},
        ).fetchall()
    total = len(rows)
    if total > limit:
        rows = [rows[round(i * (total - 1) / (limit - 1))] for i in range(limit)]
    chunks = [RetrievedChunk.from_row(r) for r in rows]
    for chunk in chunks:
        chunk.context_text = chunk.content
    return chunks, total
