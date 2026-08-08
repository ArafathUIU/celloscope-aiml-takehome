"""Domain models for document OCR and lab-report extraction."""

from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class DocumentType(str):
    """Category of an uploaded document based on format."""


class IngestedDocument(BaseModel):
    """A validated document that has been accepted by the ingestion layer.

    This model is independent of FastAPI's UploadFile and carries only
    ingestion metadata. OCR results are not attached here; they will be
    produced by a future OCR provider and handled separately.
    """

    id: UUID = Field(default_factory=uuid4, description="Unique ingestion identifier")
    original_filename: str = Field(..., description="Filename provided by the client")
    sanitized_filename: str = Field(..., description="Filename safe for filesystem use")
    extension: str = Field(..., description="Lower-case file extension including the dot")
    content_type: str | None = Field(None, description="Declared MIME type")
    size_bytes: int = Field(..., ge=0, description="Document size in bytes")
    document_type: str = Field(..., description="Broad category: pdf or image")
    temp_path: Path | None = Field(
        None,
        description="Path to the temporary copy of the document, if one was created",
    )
    ingested_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="UTC timestamp when the document was ingested",
    )


class OCRLine(BaseModel):
    """A single line of raw OCR output."""

    text: str = Field(..., description="Exact text returned by OCR for this line")


class OCRResult(BaseModel):
    """Raw output from an OCR provider."""

    raw_text: str = Field(..., description="Complete raw text extracted from the document")
    lines: list[OCRLine] = Field(
        default_factory=list,
        description="Individual lines of raw OCR output, preserving original text",
    )
    provider: str = Field(..., description="Name of the OCR provider that produced the result")
