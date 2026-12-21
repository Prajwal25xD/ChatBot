from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from app.api.schemas import ChatRequest, FeedbackRequest
from app.core.security import get_current_user
from app.database import chat_repo
from app.database.connection import get_conn
from app.generation.llm import LLMError
from app.services.chat_service import ChatService, get_chat_service

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat")
def chat(request: ChatRequest, user: str = Depends(get_current_user),
         service: ChatService = Depends(get_chat_service)):
    try:
        return service.answer(
            user, request.question,
            conversation_id=str(request.conversation_id) if request.conversation_id else None,
            document_ids=[str(d) for d in request.document_ids] if request.document_ids else None)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(503, f"The language model is unavailable: {exc}") from exc


# Declared before /chat/{conversation_id} so "history" is not parsed as an id.
@router.get("/chat/history")
def chat_history(user: str = Depends(get_current_user)):
    with get_conn() as conn:
        return {"conversations": chat_repo.list_conversations(conn, user)}


@router.get("/chat/{conversation_id}")
def get_conversation(conversation_id: UUID, user: str = Depends(get_current_user)):
    with get_conn() as conn:
        conversation = chat_repo.get_conversation(conn, str(conversation_id), user)
        if conversation is None:
            raise HTTPException(404, "Conversation not found")
        return {"conversation": conversation,
                "messages": chat_repo.list_messages(conn, str(conversation_id))}


@router.delete("/chat/{conversation_id}")
def delete_conversation(conversation_id: UUID, user: str = Depends(get_current_user)):
    with get_conn() as conn:
        if not chat_repo.delete_conversation(conn, str(conversation_id), user):
            raise HTTPException(404, "Conversation not found")
    return {"deleted": str(conversation_id)}


@router.post("/feedback")
def submit_feedback(request: FeedbackRequest, user: str = Depends(get_current_user)):
    """Stores feedback for human review. It is never applied to the knowledge
    base or to future answers automatically."""
    with get_conn() as conn:
        if chat_repo.message_owner(conn, str(request.message_id)) != user:
            raise HTTPException(404, "Message not found")
        feedback = chat_repo.upsert_feedback(
            conn, str(request.message_id), user, request.rating,
            (request.reason or "").strip() or None,
            (request.suggested_correction or "").strip() or None)
    return {"feedback": feedback}
