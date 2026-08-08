"""Tests for the OCR provider abstraction."""

import pytest

from app.adapters.ocr.base import OCRProvider
from app.models.document import OCRLine, OCRResult


class StubOCRProvider:
    """Minimal implementation used to verify the contract."""

    async def extract(self, image_bytes: bytes) -> OCRResult:
        return OCRResult(
            raw_text="Hb: 12.5\nWBC: 7,500",
            lines=[
                OCRLine(text="Hb: 12.5"),
                OCRLine(text="WBC: 7,500"),
            ],
            provider="stub",
        )


def test_implementation_satisfies_protocol() -> None:
    provider = StubOCRProvider()
    assert isinstance(provider, OCRProvider)


@pytest.mark.anyio
async def test_implementation_can_extract() -> None:
    provider = StubOCRProvider()
    result = await provider.extract(b"image")
    assert result.raw_text == "Hb: 12.5\nWBC: 7,500"
    assert len(result.lines) == 2
    assert result.lines[0].text == "Hb: 12.5"
    assert result.provider == "stub"


def test_ocr_provider_does_not_import_ai_libraries() -> None:
    import app.adapters.ocr.base as ocr_base

    forbidden = {"paddleocr", "pytesseract", "easyocr", "cv2", "torch", "transformers"}
    module_names = set(ocr_base.__dict__.keys())
    assert not forbidden.intersection(module_names)


def test_ocr_result_preserves_raw_lines() -> None:
    result = OCRResult(
        raw_text="line one\nline two",
        lines=[OCRLine(text="line one"), OCRLine(text="line two")],
        provider="test-provider",
    )
    assert result.lines[0].text == "line one"
    assert result.provider == "test-provider"
