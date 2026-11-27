"""Unit tests for the two chunking strategies."""

import pytest

from app.ingestion.chunking import chunk_text, fixed_size_chunks, recursive_chunks


def test_fixed_short_text_is_one_chunk():
    assert fixed_size_chunks("hello world", chunk_size=1000, overlap=200) == ["hello world"]


def test_fixed_empty_text_is_no_chunks():
    assert fixed_size_chunks("", chunk_size=1000, overlap=200) == []
    assert fixed_size_chunks("   ", chunk_size=1000, overlap=200) == []


def test_fixed_chunks_respect_size_and_overlap():
    text = "abcdefghij" * 250  # 2500 chars
    chunks = fixed_size_chunks(text, chunk_size=1000, overlap=200)
    # Windows start at 0, 800, 1600; the third already reaches the end.
    assert len(chunks) == 3
    assert all(len(c) <= 1000 for c in chunks)
    # Each chunk after the first repeats the previous chunk's last 200 chars.
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt[:200] == prev[-200:]
    # Joining the non-overlapping parts reconstructs the text.
    assert "".join(c[:800] for c in chunks[:-1]) + chunks[-1] == text


def test_fixed_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        fixed_size_chunks("abc", chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        fixed_size_chunks("abc", chunk_size=100, overlap=150)


def test_recursive_short_text_is_one_chunk():
    text = "First paragraph.\n\nSecond paragraph."
    assert recursive_chunks(text, chunk_size=1000, overlap=200) == [text]


def test_recursive_keeps_sentences_whole_when_they_fit():
    text = (
        "PalmMind builds chatbots. " * 10
        + "\n\n"
        + "The team uses Python and FastAPI. " * 10
    )
    chunks = recursive_chunks(text, chunk_size=200, overlap=20)
    assert all(len(c) <= 200 for c in chunks)
    # Whole sentences survive: no chunk cuts "PalmMind builds chatbots."
    assert any("PalmMind builds chatbots." in c for c in chunks)
    # All the content is covered somewhere.
    joined = " ".join(chunks)
    assert joined.count("PalmMind builds chatbots.") >= 10


def test_recursive_handles_one_very_long_sentence():
    text = "word " * 500  # one 2500-char sentence, no full stops
    chunks = recursive_chunks(text, chunk_size=500, overlap=50)
    assert chunks
    assert all(len(c) <= 500 for c in chunks)
    assert "".join(c.replace(" ", "") for c in chunks).count("word") >= 500


def test_recursive_empty_text_is_no_chunks():
    assert recursive_chunks("", chunk_size=1000, overlap=200) == []


def test_chunk_text_dispatches_and_rejects_unknown_strategy():
    text = "hello world"
    assert chunk_text(text, "fixed") == fixed_size_chunks(text)
    assert chunk_text(text, "recursive") == recursive_chunks(text)
    with pytest.raises(ValueError, match="unknown chunking strategy"):
        chunk_text(text, "semantic")
