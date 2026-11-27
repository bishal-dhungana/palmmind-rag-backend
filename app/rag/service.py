"""Conversational RAG: retrieve, then answer -- with a custom pipeline.

This is a hand-built RAG loop, not a framework chain:

1. Read the session's history and any pending booking from Redis/memory.
2. If the user is booking an interview (or finishing one), run the booking
   flow instead of retrieval: extract details with the LLM, ask for what is
   missing, and save the booking to SQLite once it is complete.
3. Otherwise embed the question, search Qdrant for the top-k chunks, and
   ask GPT-6.2 Astra to answer using ONLY that retrieved context plus the
   recent conversation history. If nothing relevant was retrieved, say so
   directly instead of making an answer up.

Every turn (user message + assistant reply) is appended to the session
history, so follow-up questions like "and what about the second one?" work.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date

from app.booking.service import (
    BookingDetails,
    extract_booking_details,
    format_missing_question,
    looks_like_booking,
    looks_like_cancel,
    missing_fields,
    validate_booking,
)
from app.db import Database, new_booking_record
from app.llm.azure_client import LLMClient
from app.rag.memory import SessionStore
from app.rag.vector_store import RetrievedChunk, VectorStore

RAG_SYSTEM_PROMPT = (
    "You are PalmMind's helpful assistant. Answer the user's question using "
    "ONLY the context below, which comes from documents the user uploaded. "
    "If the context does not contain the answer, say clearly that you do not "
    "know based on the uploaded documents -- do not invent facts. "
    "Keep the answer concise and in plain language."
)

NO_DOCUMENTS_REPLY = (
    "I couldn't find anything about that in the uploaded documents. "
    "Try uploading a document first, or ask about something it covers."
)


@dataclass
class Source:
    """One retrieved chunk, as returned to the chat client."""

    doc_id: str
    filename: str
    chunk_index: int
    score: float
    text: str

    @classmethod
    def from_chunk(cls, chunk: RetrievedChunk) -> "Source":
        return cls(
            doc_id=chunk.doc_id,
            filename=chunk.filename,
            chunk_index=chunk.chunk_index,
            score=chunk.score,
            text=chunk.text,
        )


@dataclass
class ChatResult:
    """Everything the chat endpoint returns for one user message."""

    answer: str
    sources: list[Source]
    booking_status: str | None = None  # "needs_info" | "confirmed" | None
    booking: dict | None = None


class RAGService:
    """One chat turn: booking flow first, then the RAG loop."""

    def __init__(
        self,
        llm: LLMClient,
        vector_store: VectorStore,
        sessions: SessionStore,
        db: Database,
        top_k: int = 5,
        max_history_turns: int = 6,
    ) -> None:
        self._llm = llm
        self._vector_store = vector_store
        self._sessions = sessions
        self._db = db
        self._top_k = top_k
        self._max_history_turns = max_history_turns

    def answer(self, session_id: str, message: str) -> ChatResult:
        """Handle one user message and return the reply with its sources."""
        history = self._sessions.get_history(session_id)
        pending_raw = self._sessions.get_pending_booking(session_id)
        pending = BookingDetails.from_dict(pending_raw) if pending_raw else None

        # --- interview booking path -------------------------------------
        if pending is not None or looks_like_booking(message):
            result = self._handle_booking(session_id, message, history, pending)
            self._sessions.append_turn(session_id, "user", message)
            self._sessions.append_turn(session_id, "assistant", result.answer)
            return result

        # --- RAG path ----------------------------------------------------
        self._sessions.append_turn(session_id, "user", message)
        query_vector = self._llm.embed([message])[0]
        chunks = self._vector_store.search(query_vector, self._top_k)
        if not chunks:
            answer = NO_DOCUMENTS_REPLY
            self._sessions.append_turn(session_id, "assistant", answer)
            return ChatResult(answer=answer, sources=[])

        context = "\n\n---\n\n".join(
            f"[From {chunk.filename}, chunk {chunk.chunk_index}]\n{chunk.text}"
            for chunk in chunks
        )
        recent_history = history[-self._max_history_turns :]
        messages = [{"role": "system", "content": RAG_SYSTEM_PROMPT}]
        messages.extend(recent_history)
        messages.append(
            {
                "role": "user",
                "content": f"Context from uploaded documents:\n{context}\n\nQuestion: {message}",
            }
        )
        answer = self._llm.chat(messages, max_completion_tokens=1024)
        self._sessions.append_turn(session_id, "assistant", answer)
        return ChatResult(
            answer=answer, sources=[Source.from_chunk(c) for c in chunks]
        )

    def _handle_booking(
        self,
        session_id: str,
        message: str,
        history: list[dict[str, str]],
        pending: BookingDetails | None,
    ) -> ChatResult:
        """One booking turn: extract, validate, ask or confirm."""
        if pending is not None and looks_like_cancel(message):
            self._sessions.clear_pending_booking(session_id)
            return ChatResult(
                answer="No problem -- I've cancelled the interview booking. "
                "Let me know if you'd like to book again later.",
                sources=[],
                booking_status="cancelled",
            )

        conversation = "\n".join(
            f"{turn['role']}: {turn['content']}" for turn in history
        )
        conversation += f"\nuser: {message}"
        today = date.today()
        extracted = extract_booking_details(
            self._llm, conversation, today.isoformat()
        )
        merged = (pending or BookingDetails()).merge(extracted)

        problems = validate_booking(merged, today)
        if problems:
            self._sessions.set_pending_booking(session_id, merged.to_dict())
            return ChatResult(
                answer="I couldn't use what you sent: " + "; ".join(problems) + ". "
                "Could you correct that?",
                sources=[],
                booking_status="needs_info",
                booking=merged.to_dict(),
            )

        missing = missing_fields(merged)
        if missing:
            self._sessions.set_pending_booking(session_id, merged.to_dict())
            return ChatResult(
                answer=format_missing_question(missing),
                sources=[],
                booking_status="needs_info",
                booking=merged.to_dict(),
            )

        # All four fields are present and valid: store the booking.
        assert merged.name and merged.email and merged.date and merged.time
        self._db.insert_booking(
            new_booking_record(
                uuid.uuid4().hex,
                merged.name,
                merged.email,
                merged.date,
                merged.time,
                session_id,
            )
        )
        self._sessions.clear_pending_booking(session_id)
        return ChatResult(
            answer=(
                f"Your interview is booked for {merged.date} at {merged.time}. "
                f"Thanks, {merged.name} -- a confirmation will be sent to "
                f"{merged.email}."
            ),
            sources=[],
            booking_status="confirmed",
            booking=merged.to_dict(),
        )
