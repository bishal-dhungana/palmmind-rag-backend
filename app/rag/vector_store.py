"""Qdrant vector store: where chunk embeddings live, and how they are found.

Each chunk is one Qdrant point. The point's vector is the chunk's embedding
(3072 numbers from text-embedding-3-large); the payload is plain metadata
so a search hit can always be traced back to its document and chunk:

* ``doc_id`` -- the document the chunk came from
* ``filename`` -- the uploaded file name
* ``strategy`` -- the chunking strategy used ("fixed" or "recursive")
* ``chunk_index`` -- position of the chunk inside its document
* ``text`` -- the chunk text itself, returned with search results

Similarity is cosine distance, which is the standard choice for OpenAI
embeddings.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Protocol

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)


@dataclass
class RetrievedChunk:
    """One search hit: a chunk of a document, with its similarity score."""

    doc_id: str
    filename: str
    chunk_index: int
    text: str
    score: float


class VectorStore(Protocol):
    """The interface the ingestion and RAG services need from a vector DB."""

    def upsert(
        self,
        *,
        document_id: str,
        filename: str,
        strategy: str,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> None:
        """Store one point per chunk for a document."""

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return the ``top_k`` most similar chunks to a query vector."""

    def delete_by_document(self, document_id: str) -> None:
        """Delete every point belonging to one document."""


class QdrantVectorStore:
    """VectorStore backed by Qdrant (local, Qdrant Cloud, or in-memory)."""

    def __init__(
        self, client: QdrantClient, collection: str, vector_size: int
    ) -> None:
        self._client = client
        self._collection = collection
        self._vector_size = vector_size
        self._collection_ready = False

    def _ensure_collection(self) -> None:
        """Create the collection on first use; do nothing if it exists.

        Lazy on purpose: the app boots (and /health answers) even when no
        Qdrant server is reachable yet; the first ingest/search raises a
        clear error instead of crashing startup.
        """
        if self._collection_ready:
            return
        try:
            self._client.get_collection(self._collection)
        except Exception:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=self._vector_size, distance=Distance.COSINE
                ),
            )
        self._collection_ready = True

    def upsert(
        self,
        *,
        document_id: str,
        filename: str,
        strategy: str,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self._ensure_collection()
        points = [
            PointStruct(
                id=uuid.uuid4().hex,
                vector=embedding,
                payload={
                    "doc_id": document_id,
                    "filename": filename,
                    "strategy": strategy,
                    "chunk_index": index,
                    "text": chunk,
                },
            )
            for index, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        self._ensure_collection()
        result = self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        chunks: list[RetrievedChunk] = []
        for point in result.points:
            payload = point.payload or {}
            chunks.append(
                RetrievedChunk(
                    doc_id=str(payload.get("doc_id", "")),
                    filename=str(payload.get("filename", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    text=str(payload.get("text", "")),
                    score=float(point.score),
                )
            )
        return chunks

    def delete_by_document(self, document_id: str) -> None:
        self._ensure_collection()
        self._client.delete(
            collection_name=self._collection,
            points_selector=Filter(
                must=[
                    FieldCondition(key="doc_id", match=MatchValue(value=document_id))
                ]
            ),
        )
