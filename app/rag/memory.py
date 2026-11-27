"""Chat session memory: conversation history and pending bookings.

A session is identified by a ``session_id`` string the client sends with
every chat message. Two things are kept per session:

* the conversation history -- a list of ``{"role": ..., "content": ...}``
  turns, so the LLM can answer follow-up questions in context;
* a pending booking -- the interview details collected so far when the user
  is mid-way through booking (name given, date still missing, ...).

The Redis implementation stores both under keys that expire after
``SESSION_TTL_SECONDS`` (1 hour by default). The in-memory implementation
is the same idea in plain dicts, used when REDIS_URL is "memory" (local
demos and tests).
"""

from __future__ import annotations

import json
import time
from typing import Protocol

Turn = dict[str, str]  # {"role": "user" | "assistant", "content": "..."}


class SessionStore(Protocol):
    """What the RAG service needs from any session store."""

    def get_history(self, session_id: str) -> list[Turn]:
        """All turns of a session, oldest first (empty list if new)."""

    def append_turn(self, session_id: str, role: str, content: str) -> None:
        """Append one turn to a session's history."""

    def get_pending_booking(self, session_id: str) -> dict | None:
        """The partially collected booking, or None if not booking."""

    def set_pending_booking(self, session_id: str, details: dict) -> None:
        """Save a partially collected booking for this session."""

    def clear_pending_booking(self, session_id: str) -> None:
        """Drop the pending booking (confirmed or cancelled)."""


class RedisSessionStore:
    """SessionStore backed by Redis lists (history) and keys (booking)."""

    def __init__(self, redis_client, ttl_seconds: int = 3600) -> None:
        self._redis = redis_client
        self._ttl = ttl_seconds

    def _history_key(self, session_id: str) -> str:
        return f"chat:{session_id}:history"

    def _booking_key(self, session_id: str) -> str:
        return f"chat:{session_id}:booking"

    def get_history(self, session_id: str) -> list[Turn]:
        raw = self._redis.lrange(self._history_key(session_id), 0, -1)
        turns: list[Turn] = []
        for item in raw:
            if isinstance(item, bytes):
                item = item.decode("utf-8")
            turns.append(json.loads(item))
        return turns

    def append_turn(self, session_id: str, role: str, content: str) -> None:
        key = self._history_key(session_id)
        self._redis.rpush(key, json.dumps({"role": role, "content": content}))
        self._redis.expire(key, self._ttl)

    def get_pending_booking(self, session_id: str) -> dict | None:
        raw = self._redis.get(self._booking_key(session_id))
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    def set_pending_booking(self, session_id: str, details: dict) -> None:
        self._redis.set(
            self._booking_key(session_id), json.dumps(details), ex=self._ttl
        )

    def clear_pending_booking(self, session_id: str) -> None:
        self._redis.delete(self._booking_key(session_id))


class InMemorySessionStore:
    """SessionStore kept in plain dicts (local demos, tests)."""

    def __init__(self, ttl_seconds: int = 3600) -> None:
        self._ttl = ttl_seconds
        self._history: dict[str, list[Turn]] = {}
        self._bookings: dict[str, dict] = {}
        self._expires_at: dict[str, float] = {}

    def _expired(self, session_id: str) -> bool:
        expires = self._expires_at.get(session_id)
        return expires is not None and time.time() > expires

    def _touch(self, session_id: str) -> None:
        self._expires_at[session_id] = time.time() + self._ttl

    def get_history(self, session_id: str) -> list[Turn]:
        if self._expired(session_id):
            self._history.pop(session_id, None)
            self._bookings.pop(session_id, None)
            return []
        return list(self._history.get(session_id, []))

    def append_turn(self, session_id: str, role: str, content: str) -> None:
        self._history.setdefault(session_id, []).append(
            {"role": role, "content": content}
        )
        self._touch(session_id)

    def get_pending_booking(self, session_id: str) -> dict | None:
        if self._expired(session_id):
            return None
        pending = self._bookings.get(session_id)
        return dict(pending) if pending is not None else None

    def set_pending_booking(self, session_id: str, details: dict) -> None:
        self._bookings[session_id] = dict(details)
        self._touch(session_id)

    def clear_pending_booking(self, session_id: str) -> None:
        self._bookings.pop(session_id, None)
