"""API request/response schemas for document ingestion."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class DocumentIngestionResponse(BaseModel):
    """Response returned by POST /api/v1/documents/ingest.

    This response contains only ingestion metadata. OCR results will be
    returned by a future extraction endpoint.
    """

    id: UUID = Field(..., description="Unique ingestion identifier")
    filename: str = Field(..., description="Sanitized filename")
    original_filename: str = Field(..., description="Filename provided by the client")
    extension: str = Field(..., description="Detected file extension")
    content_type: str | None = Field(None, description="Declared MIME type")
    size_bytes: int = Field(..., description="Document size in bytes")
    document_type: str = Field(..., description="Broad category: pdf or image")
    status: str = Field(
        default="validated",
        description="Ingestion status; 'validated' means accepted and ready for OCR",
    )
    message: str = Field(
        default="Document accepted. OCR processing is implemented in subsequent phases.",
        description="Human-readable status message",
    )
    ingested_at: datetime = Field(..., description="UTC timestamp when the document was ingested")
