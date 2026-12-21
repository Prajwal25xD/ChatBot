"""Request models. Responses are plain dicts built by the services, so the
structured trace can evolve without a parallel set of response classes."""
from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.core.config import get_settings


def _check_query(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("must not be empty")
    limit = get_settings().max_query_chars
    if len(value) > limit:
        raise ValueError(f"must be at most {limit} characters")
    return value


class ChatRequest(BaseModel):
    question: str
    conversation_id: UUID | None = None
    document_ids: list[UUID] | None = Field(default=None, max_length=50)

    _question = field_validator("question")(_check_query)


class SearchRequest(BaseModel):
    query: str
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"
    vector_top_k: int | None = Field(default=None, ge=1, le=200)
    keyword_top_k: int | None = Field(default=None, ge=1, le=200)
    fusion_top_k: int | None = Field(default=None, ge=1, le=200)
    final_top_k: int | None = Field(default=None, ge=1, le=50)
    similarity_threshold: float | None = Field(default=None, ge=0, le=1)
    rerank_threshold: float | None = Field(default=None, ge=0, le=1)
    vector_weight: float | None = Field(default=None, ge=0, le=10)
    keyword_weight: float | None = Field(default=None, ge=0, le=10)
    adaptive: bool = False
    document_ids: list[UUID] | None = Field(default=None, max_length=50)

    _query = field_validator("query")(_check_query)


class ContextItem(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    document_name: str = Field(default="provided context", max_length=200)
    page_number: int | None = None


class ValidateRequest(BaseModel):
    """Validate any answer. Evidence comes from `contexts` if given, otherwise
    from retrieving against `question`."""
    question: str
    answer: str = Field(min_length=1, max_length=20000)
    contexts: list[ContextItem] | None = Field(default=None, max_length=20)

    _question = field_validator("question")(_check_query)


class FeedbackRequest(BaseModel):
    message_id: UUID
    rating: Literal["positive", "negative"]
    reason: str | None = Field(default=None, max_length=2000)
    suggested_correction: str | None = Field(default=None, max_length=5000)


class EvaluationRunRequest(BaseModel):
    inject_faults: bool = True
