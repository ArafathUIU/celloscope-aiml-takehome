"""API request/response schemas for document ingestion and extraction."""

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


class LabReportMetaResponse(BaseModel):
    """Header metadata in the extraction response."""

    patient_name: str | None = Field(None, description="Patient name")
    age: int | float | str | None = Field(None, description="Patient age")
    sex: str | None = Field(None, description="Patient sex/gender")
    report_date: str | None = Field(None, description="Report date")
    report_name: str | None = Field(None, description="Report/test panel name")
    lab_name: str | None = Field(None, description="Laboratory/hospital name")
    reference_no: str | None = Field(None, description="Report reference number")


class LabResultResponse(BaseModel):
    """Single test result in the extraction response."""

    test_name: str | None = Field(None, description="Test name")
    value: float | str | None = Field(None, description="Numeric or preserved value")
    unit: str | None = Field(None, description="Canonical unit")
    reference_range: str | None = Field(None, description="Reference range")
    flag: str | None = Field(None, description="Abnormality flag")
    raw_line: str = Field(..., description="Exact OCR text for this row")


class ExtractedLabReportResponse(BaseModel):
    """Structured English lab report in the extraction response."""

    meta: LabReportMetaResponse = Field(default_factory=LabReportMetaResponse)
    results: list[LabResultResponse] = Field(default_factory=list)


class LabReportExtractionResponse(BaseModel):
    """Response returned by POST /api/v1/documents/extract.

    Carries the raw OCR text, the structured English lab report, and enough
    processing metadata to understand how the result was produced.
    """

    filename: str | None = Field(None, description="Sanitized uploaded filename")
    status: str = Field(default="success", description="Processing status")
    ocr_provider: str | None = Field(
        None,
        description="Name of the OCR provider that processed the document",
    )
    processing_time_seconds: float | None = Field(
        None,
        description="End-to-end processing time of the extraction pipeline",
    )
    applied_preprocessing: list[str] = Field(
        default_factory=list,
        description="Preprocessing operations applied before OCR, if enabled",
    )
    raw_text: str = Field(..., description="Raw OCR text, preserved verbatim")
    report: ExtractedLabReportResponse = Field(
        ...,
        description="Structured English lab report",
    )
