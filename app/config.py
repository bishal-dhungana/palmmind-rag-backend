"""Application settings, read from environment variables.

Every value has a sensible default so the app boots locally with no setup.
The only secret is AZURE_OPENAI_API_KEY, which is never written to a file:
set it in the environment of the process that runs the server.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """All configuration for the PalmMind RAG backend."""

    # Azure OpenAI (Azure AI Foundry resource). These are the verified values.
    azure_endpoint: str = "https://careers-8180-resource.services.ai.azure.com"
    azure_api_key: str = ""
    azure_api_version: str = "2024-10-21"
    azure_chat_deployment: str = "gpt-6.2-astra"
    azure_embedding_deployment: str = "text-embedding-3-large"
    embedding_dim: int = 3072

    # Vector database. "memory" runs an in-process Qdrant (good for local
    # demos and tests, data is lost on restart). Otherwise a Qdrant URL,
    # e.g. a Qdrant Cloud cluster URL.
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""  # set for Qdrant Cloud clusters that need one
    qdrant_collection: str = "documents"

    # Chat memory. "memory" keeps sessions in the process (good for local
    # demos and tests). Otherwise a Redis URL, e.g. a Redis Cloud URL.
    redis_url: str = "redis://localhost:6379"
    session_ttl_seconds: int = 3600  # chat sessions expire after 1 hour

    # SQLite file for document metadata and interview bookings.
    database_path: str = "data/palmmind.db"

    # RAG behaviour.
    top_k: int = 5  # how many chunks to retrieve per question
    max_history_turns: int = 6  # how many past turns to include in the prompt
    chunk_size: int = 1000  # characters per chunk
    chunk_overlap: int = 200  # characters shared between neighbouring chunks


def _get_env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def _get_env_int(name: str, default: int) -> int:
    return int(_get_env(name, str(default)))


def load_settings() -> Settings:
    """Build Settings from the environment, falling back to the defaults."""
    return Settings(
        azure_endpoint=_get_env(
            "AZURE_OPENAI_ENDPOINT",
            "https://careers-8180-resource.services.ai.azure.com",
        ),
        azure_api_key=_get_env("AZURE_OPENAI_API_KEY", ""),
        azure_api_version=_get_env("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        azure_chat_deployment=_get_env("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-6.2-astra"),
        azure_embedding_deployment=_get_env(
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"
        ),
        embedding_dim=_get_env_int("EMBEDDING_DIM", 3072),
        qdrant_url=_get_env("QDRANT_URL", "http://localhost:6333"),
        qdrant_api_key=_get_env("QDRANT_API_KEY", ""),
        qdrant_collection=_get_env("QDRANT_COLLECTION", "documents"),
        redis_url=_get_env("REDIS_URL", "redis://localhost:6379"),
        session_ttl_seconds=_get_env_int("SESSION_TTL_SECONDS", 3600),
        database_path=_get_env("DATABASE_PATH", "data/palmmind.db"),
        top_k=_get_env_int("TOP_K", 5),
        max_history_turns=_get_env_int("MAX_HISTORY_TURNS", 6),
        chunk_size=_get_env_int("CHUNK_SIZE", 1000),
        chunk_overlap=_get_env_int("CHUNK_OVERLAP", 200),
    )
