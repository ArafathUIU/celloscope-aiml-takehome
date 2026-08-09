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
    confidence: float | None = Field(
        None,
        description="OCR confidence score for this line, when provided by the provider",
    )
    box: list[list[float]] | None = Field(
        None,
        description="Bounding box (polygon points) for this line, when provided by the provider",
    )


class OCRResult(BaseModel):
    """Raw output from an OCR provider."""

    raw_text: str = Field(..., description="Complete raw text extracted from the document")
    lines: list[OCRLine] = Field(
        default_factory=list,
        description="Individual lines of raw OCR output, preserving original text",
    )
    provider: str = Field(..., description="Name of the OCR provider that produced the result")


class LabReportMeta(BaseModel):
    """Header metadata for an extracted lab report."""

    patient_name: str | None = Field(None, description="Patient name as extracted from the report")
    age: int | float | str | None = Field(
        None,
        description="Patient age as extracted from the report; numeric when confidently parsed",
    )
    sex: str | None = Field(None, description="Patient sex/gender as extracted from the report")
    report_date: str | None = Field(None, description="Report date as extracted from the report")
    report_name: str | None = Field(
        None,
        description="Name of the report/test panel (e.g. Complete Blood Count)",
    )
    lab_name: str | None = Field(None, description="Laboratory or hospital name")
    reference_no: str | None = Field(None, description="Report reference number")


class LabResult(BaseModel):
    """A single extracted laboratory test result."""

    test_name: str | None = Field(None, description="Name of the laboratory test")
    value: float | str | None = Field(
        None,
        description="Numeric or preserved value of the test result",
    )
    unit: str | None = Field(None, description="Canonical unit of measurement")
    reference_range: str | None = Field(None, description="Reference range from the report")
    flag: str | None = Field(None, description="Abnormality flag, e.g. H, L, Normal")
    raw_line: str = Field(..., description="Exact OCR text for this result row")


class ExtractedLabReport(BaseModel):
    """Structured English representation of a lab report."""

    meta: LabReportMeta = Field(default_factory=LabReportMeta)
    results: list[LabResult] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    """Full extraction response, preserving raw OCR and structured output."""

    raw_text: str = Field(..., description="Raw OCR text, preserved verbatim")
    report: ExtractedLabReport = Field(..., description="Structured English extraction")
