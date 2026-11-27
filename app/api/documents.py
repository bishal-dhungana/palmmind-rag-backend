"""Document endpoints: upload, list, delete."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.deps import get_ingestion_service
from app.ingestion.service import IngestionService

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per file


class DocumentResponse(BaseModel):
    """What a successful upload (or a listed document) looks like."""

    id: str
    filename: str
    chunking_strategy: str
    chunk_count: int


@router.post("/upload", response_model=DocumentResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    strategy: str = Form("fixed"),
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentResponse:
    """Upload a .pdf or .txt file and ingest it.

    ``strategy`` picks the chunking strategy: ``"fixed"`` (sliding window)
    or ``"recursive"`` (paragraph / sentence aware). Defaults to ``"fixed"``.
    """
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file is larger than 20 MB")
    if not file.filename:
        raise HTTPException(status_code=400, detail="a file name is required")
    try:
        ingested = service.ingest(file.filename, data, strategy)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DocumentResponse(
        id=ingested.id,
        filename=ingested.filename,
        chunking_strategy=ingested.chunking_strategy,
        chunk_count=ingested.chunk_count,
    )


@router.get("", response_model=list[DocumentResponse])
def list_documents(
    service: IngestionService = Depends(get_ingestion_service),
) -> list[DocumentResponse]:
    """List every ingested document, newest first."""
    return [
        DocumentResponse(
            id=record.id,
            filename=record.filename,
            chunking_strategy=record.chunking_strategy,
            chunk_count=record.chunk_count,
        )
        for record in service.list_documents()
    ]


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id: str,
    service: IngestionService = Depends(get_ingestion_service),
) -> None:
    """Delete a document's metadata and all of its chunks from Qdrant."""
    if not service.delete(document_id):
        raise HTTPException(status_code=404, detail="document not found")
