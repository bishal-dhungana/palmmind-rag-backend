"""PalmMind RAG backend: FastAPI app entrypoint."""

from __future__ import annotations

from fastapi import FastAPI

from app.api import chat, documents
from app.deps import lifespan


def create_app() -> FastAPI:
    """Build the FastAPI app (a factory, so tests can build their own)."""
    app = FastAPI(
        title="PalmMind RAG Backend",
        description=(
            "Document ingestion (PDF/TXT) with selectable chunking into "
            "Qdrant, and a conversational RAG API with Redis chat memory "
            "and LLM-driven interview booking."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(documents.router)
    app.include_router(chat.router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "service": "PalmMind RAG Backend",
            "docs": "/docs",
            "health": "/health",
        }

    return app


app = create_app()
