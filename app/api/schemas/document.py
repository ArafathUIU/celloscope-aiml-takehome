"""API request/response schemas for document ingestion and extraction."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class DocumentIngestionResponse(BaseModel):
    """Response returned by POST /api/v1/documents/ingest.

    This response contains only ingestion metadata. OCR results will be
    returned by a future extraction endpoint.
    """

    id: UUID = Field(
        ...,
        description="Unique ingestion identifier",
        examples=["3f3e2c1a-9b6d-4f2e-8a1b-2c3d4e5f6a7b"],
    )
    filename: str = Field(
        ...,
        description="Sanitized filename",
        examples=["report.pdf"],
    )
    original_filename: str = Field(
        ...,
        description="Filename provided by the client",
        examples=["report.pdf"],
    )
    extension: str = Field(
        ...,
        description="Detected file extension",
        examples=[".pdf"],
    )
    content_type: str | None = Field(
        None,
        description="Declared MIME type",
        examples=["application/pdf"],
    )
    size_bytes: int = Field(
        ...,
        description="Document size in bytes",
        examples=[24576],
    )
    document_type: str = Field(
        ...,
        description="Broad category: pdf or image",
        examples=["pdf"],
    )
    status: str = Field(
        default="validated",
        description="Ingestion status; 'validated' means accepted and ready for OCR",
        examples=["validated"],
    )
    message: str = Field(
        default="Document accepted.",
        description="Human-readable status message",
        examples=["Document accepted."],
    )
    ingested_at: datetime = Field(
        ...,
        description="UTC timestamp when the document was ingested",
        examples=["2024-01-15T10:30:00Z"],
    )


class LabReportMetaResponse(BaseModel):
    """Header metadata in the extraction response."""

    patient_name: str | None = Field(
        None,
        description="Patient name",
        examples=["Jane Doe"],
    )
    age: int | float | str | None = Field(
        None,
        description="Patient age",
        examples=[34],
    )
    sex: str | None = Field(
        None,
        description="Patient sex/gender",
        examples=["F"],
    )
    report_date: str | None = Field(
        None,
        description="Report date",
        examples=["2024-01-15"],
    )
    report_name: str | None = Field(
        None,
        description="Report/test panel name",
        examples=["Complete Blood Count"],
    )
    lab_name: str | None = Field(
        None,
        description="Laboratory/hospital name",
        examples=["City Medical Lab"],
    )
    reference_no: str | None = Field(
        None,
        description="Report reference number",
        examples=["LN-2024-0012"],
    )


class LabResultResponse(BaseModel):
    """Single test result in the extraction response."""

    test_name: str | None = Field(
        None,
        description="Test name",
        examples=["Hemoglobin"],
    )
    value: float | str | None = Field(
        None,
        description="Numeric or preserved value",
        examples=[12.5],
    )
    unit: str | None = Field(
        None,
        description="Canonical unit",
        examples=["g/dL"],
    )
    reference_range: str | None = Field(
        None,
        description="Reference range",
        examples=["11.5 - 15.5"],
    )
    flag: str | None = Field(
        None,
        description="Abnormality flag",
        examples=["L"],
    )
    raw_line: str = Field(
        ...,
        description="Exact OCR text for this row",
        examples=["Hb: 12.5 mg/dL"],
    )


class ExtractedLabReportResponse(BaseModel):
    """Structured English lab report in the extraction response."""

    meta: LabReportMetaResponse = Field(default_factory=LabReportMetaResponse)
    results: list[LabResultResponse] = Field(default_factory=list)


class LabReportExtractionResponse(BaseModel):
    """Response returned by POST /api/v1/documents/extract.

    Carries the raw OCR text, the structured English lab report, and enough
    processing metadata to understand how the result was produced.
    """

    filename: str | None = Field(
        None,
        description="Sanitized uploaded filename",
        examples=["scan.png"],
    )
    status: str = Field(
        default="success",
        description="Processing status",
        examples=["success"],
    )
    ocr_provider: str | None = Field(
        None,
        description="Name of the OCR provider that processed the document",
        examples=["mock"],
    )
    processing_time_seconds: float | None = Field(
        None,
        description="End-to-end processing time of the extraction pipeline",
        examples=[0.42],
    )
    applied_preprocessing: list[str] = Field(
        default_factory=list,
        description="Preprocessing operations applied before OCR, if enabled",
        examples=[["deskew", "adaptive_threshold"]],
    )
    raw_text: str = Field(
        ...,
        description="Raw OCR text, preserved verbatim",
        examples=["Patient: Jane Doe\nHb: 12.5 mg/dL"],
    )
    report: ExtractedLabReportResponse = Field(
        ...,
        description="Structured English lab report",
    )
