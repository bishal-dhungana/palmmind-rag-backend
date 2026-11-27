"""Shared test fixtures: a stub LLM and in-memory backends.

The stub LLM behaves like a tiny, deterministic Azure:
* embeddings are a bag-of-words over a fixed vocabulary (8 dims), so a
  question about "PalmMind" retrieves chunks that mention "PalmMind";
* chat answers with a canned sentence, except extraction calls (whose
  system prompt says "extract"), where it pulls name/email/date/time out
  of the conversation with regexes -- enough to drive the booking flow.
"""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.db import Database
from app.deps import get_settings
from app.main import create_app
from app.rag.memory import InMemorySessionStore
from app.rag.vector_store import QdrantVectorStore

VOCAB = ["palmmind", "interview", "python", "fastapi", "rag", "redis", "qdrant", "booking"]

_NAME_RE = re.compile(
    r"(?:my name is|i am|i'm)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")


class StubLLM:
    """Deterministic stand-in for AzureOpenAIClient."""

    def __init__(self) -> None:
        self.answer_text = "This is a stubbed answer based on the uploaded documents."

    def chat(self, messages, *, max_completion_tokens=1024, response_format=None):
        if any("extract" in m.get("content", "").lower() for m in messages):
            # Only the user's words count: the system prompt itself mentions
            # today's date ("Today is ..."), which must not be extracted.
            conversation = " ".join(
                m.get("content", "") for m in messages if m.get("role") == "user"
            )
            name = _NAME_RE.search(conversation)
            email = _EMAIL_RE.search(conversation)
            date = _DATE_RE.search(conversation)
            time = _TIME_RE.search(conversation)
            return json.dumps(
                {
                    "name": name.group(1) if name else None,
                    "email": email.group(0) if email else None,
                    "date": date.group(0) if date else None,
                    "time": f"{time.group(1)}:{time.group(2)}" if time else None,
                }
            )
        return self.answer_text

    def embed(self, texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            # 1.0 for each vocabulary word present, 0.1 otherwise: never a
            # zero vector, and matching words dominate cosine similarity.
            vectors.append([1.0 if word in lowered else 0.1 for word in VOCAB])
        return vectors


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch):
    # Sandbox quirk: the NO_PROXY list contains bracketed IPv6 entries
    # ("[::1]") that httpx's proxy parser rejects. Starlette's TestClient
    # builds an httpx client from the environment, so sanitise it here.
    # The app's own Azure client uses trust_env=False and is unaffected.
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def stub_llm() -> StubLLM:
    return StubLLM()


@pytest.fixture
def vector_store() -> QdrantVectorStore:
    return QdrantVectorStore(QdrantClient(":memory:"), "documents", len(VOCAB))


@pytest.fixture
def sessions() -> InMemorySessionStore:
    return InMemorySessionStore()


@pytest.fixture
def db(tmp_path) -> Database:
    database = Database(str(tmp_path / "test.db"))
    yield database
    database.close()


@pytest.fixture
def client(monkeypatch, tmp_path, db, vector_store, sessions, stub_llm):
    """A TestClient whose app.state uses in-memory/fake backends."""
    monkeypatch.setenv("QDRANT_URL", "memory")
    monkeypatch.setenv("REDIS_URL", "memory")
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "app.db"))
    app = create_app()
    with TestClient(app) as test_client:
        test_client.app.state.db = db
        test_client.app.state.vector_store = vector_store
        test_client.app.state.sessions = sessions
        test_client.app.state.azure_client = stub_llm
        yield test_client
