"""Lab-report extraction provider abstraction."""

from typing import Protocol, runtime_checkable

from app.models.document import ExtractionResult, OCRResult


@runtime_checkable
class LabReportExtractor(Protocol):
    """Protocol for extracting structured lab reports from OCR output.

    Implementations may be deterministic parsers, LLM-based extractors, or
    mock providers. The protocol keeps the extraction service independent of
    any specific extraction technology.
    """

    async def extract(self, ocr_result: OCRResult) -> ExtractionResult:
        """Extract a structured lab report from OCR output.

        Args:
            ocr_result: Raw OCR output returned by an OCR provider.

        Returns:
            A domain-level extraction result containing the raw OCR text and
            the structured English lab report.
        """
        ...
