"""Domain models for document OCR and lab-report extraction."""

from pydantic import BaseModel, Field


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
