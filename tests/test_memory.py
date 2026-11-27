"""Tests for the Redis-backed session store, using fakeredis."""

import fakeredis

from app.rag.memory import RedisSessionStore


def test_redis_session_store_roundtrip():
    store = RedisSessionStore(fakeredis.FakeRedis(), ttl_seconds=3600)
    assert store.get_history("s1") == []
    assert store.get_pending_booking("s1") is None

    store.append_turn("s1", "user", "hello")
    store.append_turn("s1", "assistant", "hi there")
    assert store.get_history("s1") == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]

    store.set_pending_booking(
        "s1", {"name": "Bishal", "email": None, "date": None, "time": None}
    )
    assert store.get_pending_booking("s1")["name"] == "Bishal"

    store.clear_pending_booking("s1")
    assert store.get_pending_booking("s1") is None
    # Clearing the booking leaves the history untouched.
    assert len(store.get_history("s1")) == 2


def test_redis_session_store_respects_zero_ttl():
    # A zero TTL expires keys immediately: history does not survive.
    store = RedisSessionStore(fakeredis.FakeRedis(), ttl_seconds=0)
    store.append_turn("s1", "user", "hello")
    assert store.get_history("s1") == []
