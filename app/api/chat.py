"""Chat endpoint: one message in, an answer (and sources) out."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.deps import get_rag_service
from app.rag.service import RAGService

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


class ChatRequest(BaseModel):
    """One chat turn. ``session_id`` groups turns into a conversation."""

    session_id: str = Field(..., min_length=1, description="Conversation id, e.g. a UUID")
    message: str = Field(..., min_length=1, description="The user's message")


class SourceResponse(BaseModel):
    """One retrieved chunk behind the answer."""

    doc_id: str
    filename: str
    chunk_index: int
    score: float
    text: str


class ChatResponse(BaseModel):
    """The reply: the answer, its sources, and any booking state."""

    session_id: str
    answer: str
    sources: list[SourceResponse] = []
    booking_status: str | None = None  # "needs_info" | "confirmed" | "cancelled"
    booking: dict | None = None


@router.post("", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    service: RAGService = Depends(get_rag_service),
) -> ChatResponse:
    """Send a message. Answers come from the uploaded documents (RAG); if
    the message is about booking an interview, the booking flow runs
    instead and ``booking_status`` / ``booking`` describe its state."""
    result = service.answer(request.session_id, request.message)
    return ChatResponse(
        session_id=request.session_id,
        answer=result.answer,
        sources=[
            SourceResponse(
                doc_id=source.doc_id,
                filename=source.filename,
                chunk_index=source.chunk_index,
                score=source.score,
                text=source.text,
            )
            for source in result.sources
        ],
        booking_status=result.booking_status,
        booking=result.booking,
    )
