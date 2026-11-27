"""Wiring: build the clients/services once at startup, hand them to routes.

The lifespan creates one of each dependency and stores them on
``app.state``; the ``get_*`` functions below read them back per request.
Tests replace ``app.state`` attributes with in-memory/fake/stub versions
before making requests, which is how the API is tested without Azure,
Qdrant or Redis running.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from typing import AsyncIterator

import redis
from fastapi import FastAPI, HTTPException, Request
from qdrant_client import QdrantClient

from app.config import Settings, load_settings
from app.db import Database
from app.ingestion.service import IngestionService
from app.llm.azure_client import AzureOpenAIClient, LLMClient
from app.rag.memory import InMemorySessionStore, RedisSessionStore, SessionStore
from app.rag.service import RAGService
from app.rag.vector_store import QdrantVectorStore, VectorStore


@lru_cache
def get_settings() -> Settings:
    """Settings are loaded once per process."""
    return load_settings()


def build_azure_client(settings: Settings) -> AzureOpenAIClient:
    """Real Azure OpenAI client. Raises if the API key is missing."""
    return AzureOpenAIClient(
        endpoint=settings.azure_endpoint,
        api_key=settings.azure_api_key,
        api_version=settings.azure_api_version,
        chat_deployment=settings.azure_chat_deployment,
        embedding_deployment=settings.azure_embedding_deployment,
    )


def build_vector_store(settings: Settings) -> VectorStore:
    """Qdrant store. QDRANT_URL=memory runs an in-process Qdrant."""
    if settings.qdrant_url == "memory":
        client = QdrantClient(":memory:")
    else:
        client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
        )
    return QdrantVectorStore(
        client, settings.qdrant_collection, settings.embedding_dim
    )


def build_session_store(settings: Settings) -> SessionStore:
    """Redis store, or an in-process one when REDIS_URL=memory."""
    if settings.redis_url == "memory":
        return InMemorySessionStore(settings.session_ttl_seconds)
    client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    return RedisSessionStore(client, settings.session_ttl_seconds)


def build_database(settings: Settings) -> Database:
    return Database(settings.database_path)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create shared clients at startup; close them at shutdown."""
    settings = get_settings()
    app.state.settings = settings
    app.state.db = build_database(settings)
    app.state.vector_store = build_vector_store(settings)
    app.state.sessions = build_session_store(settings)
    # The LLM client is optional at boot so /health works without a key;
    # chat and upload endpoints return 503 until it is configured.
    app.state.azure_client = None
    if settings.azure_api_key:
        app.state.azure_client = build_azure_client(settings)
    yield
    llm_client = getattr(app.state, "azure_client", None)
    close = getattr(llm_client, "close", None)
    if callable(close):
        close()
    app.state.db.close()


def _get_state(request: Request, name: str) -> object:
    value = getattr(request.app.state, name, None)
    if value is None:
        raise HTTPException(status_code=503, detail=f"{name} is not configured")
    return value


def get_db(request: Request) -> Database:
    return _get_state(request, "db")  # type: ignore[return-value]


def get_vector_store(request: Request) -> VectorStore:
    return _get_state(request, "vector_store")  # type: ignore[return-value]


def get_session_store(request: Request) -> SessionStore:
    return _get_state(request, "sessions")  # type: ignore[return-value]


def get_llm(request: Request) -> LLMClient:
    return _get_state(request, "azure_client")  # type: ignore[return-value]


def get_ingestion_service(request: Request) -> IngestionService:
    settings = get_settings()
    return IngestionService(
        llm=get_llm(request),
        vector_store=get_vector_store(request),
        db=get_db(request),
    )


def get_rag_service(request: Request) -> RAGService:
    settings = get_settings()
    return RAGService(
        llm=get_llm(request),
        vector_store=get_vector_store(request),
        sessions=get_session_store(request),
        db=get_db(request),
        top_k=settings.top_k,
        max_history_turns=settings.max_history_turns,
    )
