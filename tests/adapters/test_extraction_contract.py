"""Tests for the lab-report extraction provider abstraction."""


from app.adapters.extraction.base import LabReportExtractor
from app.models.document import ExtractedLabReport, ExtractionResult, OCRResult


class StubExtractor:
    """Minimal implementation used to verify the contract."""

    async def extract(self, ocr_result: OCRResult) -> ExtractionResult:
        return ExtractionResult(
            raw_text=ocr_result.raw_text,
            report=ExtractedLabReport(),
        )


def test_implementation_satisfies_protocol() -> None:
    extractor = StubExtractor()
    assert isinstance(extractor, LabReportExtractor)
