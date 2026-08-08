"""Tests for the lab-report extraction service."""

import pytest

from app.adapters.extraction.deterministic import DeterministicLabReportExtractor
from app.adapters.ocr.mock import MockOCRProvider
from app.models.document import ExtractionResult
from app.services.extraction import ExtractionService


@pytest.fixture
def service() -> ExtractionService:
    return ExtractionService(
        ocr_provider=MockOCRProvider(),
        extractor=DeterministicLabReportExtractor(),
    )


@pytest.mark.anyio
async def test_service_returns_extraction_result(service: ExtractionService) -> None:
    result = await service.extract(b"fake-image")

    assert isinstance(result, ExtractionResult)
    assert "Mock OCR result" in result.raw_text
    assert len(result.report.results) >= 1


@pytest.mark.anyio
async def test_service_propagates_ocr_error(service: ExtractionService) -> None:
    with pytest.raises(ValueError, match="image_bytes must not be empty"):
        await service.extract(b"")


