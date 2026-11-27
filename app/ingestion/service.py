"""Document ingestion: extract -> chunk -> embed -> store.

One uploaded file becomes one row in the SQLite ``documents`` table and one
Qdrant point per chunk. Each point's payload carries the document id, the
file name, the chunking strategy and the chunk index, so search results can
always be traced back to the file they came from.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from app.db import Database, new_document_record
from app.ingestion.chunking import CHUNKING_STRATEGIES, chunk_text
from app.ingestion.extract import extract_text
from app.llm.azure_client import LLMClient
from app.rag.vector_store import VectorStore

# Azure's embeddings endpoint accepts a list of inputs; 100 per call keeps
# requests small and makes failures easy to retry per batch.
EMBED_BATCH_SIZE = 100


@dataclass
class IngestedDocument:
    """What the upload endpoint returns after a successful ingestion."""

    id: str
    filename: str
    chunking_strategy: str
    chunk_count: int


class IngestionService:
    """Runs the full ingestion pipeline for one uploaded file."""

    def __init__(self, llm: LLMClient, vector_store: VectorStore, db: Database) -> None:
        self._llm = llm
        self._vector_store = vector_store
        self._db = db

    def ingest(self, filename: str, data: bytes, strategy: str) -> IngestedDocument:
        """Extract, chunk, embed and store one file. Returns its summary."""
        if strategy not in CHUNKING_STRATEGIES:
            raise ValueError(
                f"unknown chunking strategy: {strategy!r} "
                f"(choose one of {', '.join(CHUNKING_STRATEGIES)})"
            )
        text = extract_text(filename, data)
        chunks = chunk_text(text, strategy)
        if not chunks:
            raise ValueError("no chunks produced from the uploaded file")

        # Embed in batches so a very large document never sends one huge request.
        embeddings: list[list[float]] = []
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            embeddings.extend(self._llm.embed(chunks[start : start + EMBED_BATCH_SIZE]))

        document_id = uuid.uuid4().hex
        self._vector_store.upsert(
            document_id=document_id,
            filename=filename,
            strategy=strategy,
            chunks=chunks,
            embeddings=embeddings,
        )
        self._db.insert_document(
            new_document_record(document_id, filename, strategy, len(chunks))
        )
        return IngestedDocument(
            id=document_id,
            filename=filename,
            chunking_strategy=strategy,
            chunk_count=len(chunks),
        )

    def list_documents(self) -> list:
        """All ingested documents, newest first."""
        from app.db import DocumentRecord

        return self._db.list_documents()

    def delete(self, document_id: str) -> bool:
        """Remove a document from SQLite and Qdrant. True if it existed."""
        removed = self._db.delete_document(document_id)
        if removed:
            self._vector_store.delete_by_document(document_id)
        return removed
