"""The two chunking strategies, written from scratch (no LangChain).

Both split a document's text into chunks of at most ``chunk_size``
characters, with ``overlap`` characters shared between neighbouring chunks
so that a sentence straddling a boundary is still searchable in full.

1. ``fixed`` -- a plain sliding window over the characters. Simple and
   predictable: chunk *i* starts ``chunk_size - overlap`` characters after
   chunk *i-1* starts.
2. ``recursive`` -- split on structure first (paragraphs, then sentences,
   then words), then pack the pieces into chunks. This keeps paragraphs and
   sentences whole whenever they fit, so chunks read naturally.
"""

from __future__ import annotations

import re

CHUNKING_STRATEGIES = ("fixed", "recursive")

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _validate(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")


def fixed_size_chunks(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text with a sliding window of ``chunk_size`` chars.

    The window advances by ``chunk_size - overlap`` each step, so each chunk
    after the first repeats the last ``overlap`` characters of the previous
    chunk. A text shorter than ``chunk_size`` becomes a single chunk.
    """
    _validate(chunk_size, overlap)
    if not text or not text.strip():
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def _split_recursively(text: str, chunk_size: int) -> list[str]:
    """Break text into atomic pieces, each at most ``chunk_size`` long.

    Paragraphs first, then sentences, then words -- so the pieces keep as
    much natural structure as fits in one chunk.
    """
    pieces: list[str] = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= chunk_size:
            pieces.append(paragraph)
            continue
        for sentence in _SENTENCE_SPLIT.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= chunk_size:
                pieces.append(sentence)
                continue
            # One very long sentence: pack its words greedily.
            current = ""
            for word in sentence.split():
                candidate = word if not current else f"{current} {word}"
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        pieces.append(current)
                    current = word
                    while len(current) > chunk_size:
                        pieces.append(current[:chunk_size])
                        current = current[chunk_size:]
            if current:
                pieces.append(current)
    return pieces


def recursive_chunks(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text on structure (paragraph -> sentence -> word), then pack.

    Pieces are joined with blank lines until the next piece would exceed
    ``chunk_size``. When a chunk is closed, the next one starts with the
    last ``overlap`` characters of the previous chunk, so context survives
    the boundary.
    """
    _validate(chunk_size, overlap)
    if not text or not text.strip():
        return []
    pieces = _split_recursively(text, chunk_size)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = piece if not current else f"{current}\n\n{piece}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
        # Start the next chunk with the tail of the previous one (overlap).
        tail = current[-overlap:] if overlap > 0 and current else ""
        current = f"{tail}\n\n{piece}" if tail else piece
        # A tail + piece can still exceed the limit; hard-split it.
        while len(current) > chunk_size:
            chunks.append(current[:chunk_size])
            current = current[chunk_size - overlap :]
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, strategy: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Chunk ``text`` with the named strategy: ``"fixed"`` or ``"recursive"``."""
    if strategy == "fixed":
        return fixed_size_chunks(text, chunk_size, overlap)
    if strategy == "recursive":
        return recursive_chunks(text, chunk_size, overlap)
    raise ValueError(
        f"unknown chunking strategy: {strategy!r} (choose 'fixed' or 'recursive')"
    )
