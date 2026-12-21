from __future__ import annotations

from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core.config import get_settings
from app.core.security import get_current_user, validate_upload
from app.database import documents_repo as repo
from app.database.connection import get_conn
from app.ingestion.pipeline import IngestionPipeline

router = APIRouter(prefix="/api/documents", tags=["documents"])
MEDIA_TYPES = {
    "pdf": "application/pdf", "txt": "text/plain; charset=utf-8", "csv": "text/csv; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def get_pipeline() -> IngestionPipeline:
    return IngestionPipeline()


def _owned(document_id: UUID, user: str, must_own: bool = False) -> dict:
    with get_conn() as conn:
        doc = repo.get_document(conn, str(document_id), user)
    if doc is None or (must_own and doc["owner_id"] != user):
        # 404 either way: do not reveal that someone else's document exists.
        raise HTTPException(404, "Document not found")
    return doc


@router.post("/upload", status_code=202)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    visibility: Literal["private", "shared"] = Form("private"),
    user: str = Depends(get_current_user),
    pipeline: IngestionPipeline = Depends(get_pipeline),
):
    """Registers the file and processes it in the background. Poll
    GET /api/documents/{id} until `status` is `ready` or `failed`."""
    limit = get_settings().max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)  # never buffer more than the limit
    filename, doc_type = validate_upload(file.filename or "", data)
    result = pipeline.register_upload(user, filename, doc_type, data, visibility)
    if result.version_id:
        background.add_task(pipeline.process_version, result.document_id, result.version_id)
    with get_conn() as conn:
        doc = repo.get_document(conn, result.document_id, user)
    return {"outcome": result.outcome, "document": doc}


@router.get("")
def list_documents(user: str = Depends(get_current_user)):
    with get_conn() as conn:
        return {"documents": repo.list_documents(conn, user)}


@router.get("/{document_id}")
def get_document(document_id: UUID, user: str = Depends(get_current_user)):
    doc = _owned(document_id, user)
    with get_conn() as conn:
        return {"document": doc, "versions": repo.list_versions(conn, str(document_id)),
                "chunks": repo.list_chunks(conn, str(document_id), limit=200)}


@router.get("/{document_id}/file")
def download_document(document_id: UUID, user: str = Depends(get_current_user)):
    """The original file, so citations can link to the source (PDFs open at #page=N)."""
    doc = _owned(document_id, user)
    with get_conn() as conn:
        version = repo.current_version(conn, str(document_id))
    if version is None:
        raise HTTPException(404, "Document has no processed version")
    path = Path(version["file_path"]).resolve()
    storage = Path(get_settings().storage_dir).resolve()
    if storage not in path.parents or not path.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(path, media_type=MEDIA_TYPES.get(doc["doc_type"], "application/octet-stream"),
                        filename=doc["filename"], content_disposition_type="inline")


@router.delete("/{document_id}")
def delete_document(document_id: UUID, user: str = Depends(get_current_user),
                    pipeline: IngestionPipeline = Depends(get_pipeline)):
    _owned(document_id, user, must_own=True)
    pipeline.delete_document(str(document_id))
    return {"deleted": str(document_id)}


@router.post("/{document_id}/reprocess", status_code=202)
def reprocess_document(document_id: UUID, background: BackgroundTasks,
                       user: str = Depends(get_current_user),
                       pipeline: IngestionPipeline = Depends(get_pipeline)):
    """Re-parses and re-chunks the stored file with the current settings. Chunks
    whose text is unchanged keep their vectors (unless the embedding model changed)."""
    doc = _owned(document_id, user, must_own=True)
    if doc["status"] == "processing":
        raise HTTPException(409, "Document is already being processed")
    try:
        result = pipeline.register_reprocess(str(document_id))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    background.add_task(pipeline.process_version, result.document_id, result.version_id)
    return {"outcome": "reprocessing", "document": _owned(document_id, user)}
