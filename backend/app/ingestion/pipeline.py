"""Ingestion pipeline: register upload -> parse -> clean -> chunk -> embed -> store.

Registration (fast, done in the request) is split from processing (slow, run
as a background task) so uploads return immediately with a status to poll.
"""
from __future__ import annotations

import hashlib
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.logging import get_logger, log_event
from app.database import documents_repo as repo
from app.database.connection import get_conn
from app.embeddings.service import EmbeddingService, get_embedding_service
from app.ingestion.chunking import chunk_blocks
from app.ingestion.cleaning import clean_blocks
from app.ingestion.parsers import parse_document

logger = get_logger(__name__)


@dataclass
class RegisterResult:
    document_id: str
    version_id: str | None  # None when nothing needs processing
    outcome: str  # created | new_version | duplicate


class IngestionPipeline:
    def __init__(self, settings: Settings | None = None,
                 embedder: EmbeddingService | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedding_service()

    # ------------------------------------------------------------ registration
    def register_upload(self, owner_id: str, filename: str, doc_type: str, data: bytes,
                        visibility: str = "private") -> RegisterResult:
        content_hash = hashlib.sha256(data).hexdigest()
        with get_conn() as conn:
            duplicate = repo.find_by_hash(conn, owner_id, content_hash)
            if duplicate and duplicate["status"] in ("ready", "processing", "pending"):
                log_event(logger, "ingestion_duplicate_skipped", document_id=str(duplicate["id"]))
                return RegisterResult(str(duplicate["id"]), None, "duplicate")

            existing = repo.find_by_filename(conn, owner_id, filename)
            if existing:
                document_id, outcome = str(existing["id"]), "new_version"
            else:
                document_id = repo.create_document(conn, owner_id, filename, doc_type, visibility)
                outcome = "created"

            path = self._store_file(document_id, content_hash, doc_type, data)
            version = repo.create_version(conn, document_id, content_hash, str(path), len(data), "upload")
            repo.set_status(conn, document_id, "processing")
        return RegisterResult(document_id, str(version["id"]), outcome)

    def register_reprocess(self, document_id: str) -> RegisterResult:
        with get_conn() as conn:
            current = repo.current_version(conn, document_id)
            if current is None:
                raise ValueError("Document has no processed version to reprocess")
            version = repo.create_version(
                conn, document_id, current["content_hash"], current["file_path"],
                current["file_size"], "reprocess",
            )
            repo.set_status(conn, document_id, "processing")
        return RegisterResult(document_id, str(version["id"]), "new_version")

    def _store_file(self, document_id: str, content_hash: str, doc_type: str, data: bytes) -> Path:
        folder = Path(self.settings.storage_dir) / document_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{content_hash[:16]}.{doc_type}"
        path.write_bytes(data)
        return path

    # -------------------------------------------------------------- processing
    def process_version(self, document_id: str, version_id: str) -> None:
        """Runs the heavy part. Never raises: failures are recorded on the document."""
        started = time.perf_counter()
        try:
            stats = self._process(document_id, version_id)
            log_event(
                logger, "ingestion_completed", document_id=document_id, version_id=version_id,
                total_ms=round((time.perf_counter() - started) * 1000), **stats,
            )
        except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
            logger.exception("ingestion_failed", extra={"document_id": document_id})
            message = f"{type(exc).__name__}: {exc}"[:500]
            with get_conn() as conn:
                repo.delete_version(conn, version_id)
                has_previous = repo.current_version(conn, document_id) is not None
                # Keep serving the previous version if there is one.
                repo.set_status(conn, document_id, "ready" if has_previous else "failed", message)

    def _process(self, document_id: str, version_id: str) -> dict:
        s = self.settings
        with get_conn() as conn:
            version = repo.get_version(conn, version_id)
        if version is None:
            raise ValueError("Version not found")
        doc_type = Path(version["file_path"]).suffix.lstrip(".")
        data = Path(version["file_path"]).read_bytes()

        parsed = parse_document(data, doc_type)
        blocks = clean_blocks(parsed.blocks)
        chunks = chunk_blocks(blocks, s.chunk_size, s.chunk_overlap)
        if not chunks:
            raise ValueError("No extractable text found in the document")

        with get_conn() as conn:
            model_id = repo.get_or_create_embedding_model(conn, self.embedder.info)
            reusable = repo.existing_embeddings_by_hash(
                conn, document_id, model_id, [c.content_hash for c in chunks]
            )

        # Embed only chunks whose text is new for this document + model.
        to_embed = [c for c in chunks if c.content_hash not in reusable]
        embed_started = time.perf_counter()
        vectors = self.embedder.embed_documents([c.embedding_text for c in to_embed])
        embed_ms = round((time.perf_counter() - embed_started) * 1000)

        # One transaction: chunks, vectors and the switch of "current version".
        with get_conn() as conn:
            chunk_ids = repo.insert_chunks(conn, document_id, version_id, chunks)
            new_ids = []
            for chunk, chunk_id in zip(chunks, chunk_ids):
                source = reusable.get(chunk.content_hash)
                if source:
                    repo.copy_embedding(conn, source, chunk_id, model_id)
                else:
                    new_ids.append(chunk_id)
            repo.insert_embeddings(conn, new_ids, vectors, model_id)
            repo.finalize_version(
                conn, document_id, version_id, page_count=parsed.page_count,
                chunk_count=len(chunks), embedded=len(to_embed),
                reused=len(chunks) - len(to_embed), chunk_size=s.chunk_size,
                chunk_overlap=s.chunk_overlap, model_id=model_id,
            )
        return {
            "chunks": len(chunks), "chunks_embedded": len(to_embed),
            "chunks_reused": len(chunks) - len(to_embed), "embed_ms": embed_ms,
            "pages": parsed.page_count,
        }

    # ------------------------------------------------------------------ delete
    def delete_document(self, document_id: str) -> None:
        with get_conn() as conn:
            repo.delete_document(conn, document_id)
        shutil.rmtree(Path(self.settings.storage_dir) / document_id, ignore_errors=True)
        log_event(logger, "document_deleted", document_id=document_id)
