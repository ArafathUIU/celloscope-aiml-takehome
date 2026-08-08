"""Tests for the mock OCR provider."""

import pytest

from app.adapters.ocr.base import OCRProvider
from app.adapters.ocr.mock import MockOCRProvider


@pytest.fixture
def provider() -> MockOCRProvider:
    return MockOCRProvider()


def test_satisfies_protocol(provider: MockOCRProvider) -> None:
    assert isinstance(provider, OCRProvider)


@pytest.mark.anyio
async def test_returns_valid_domain_result(provider: MockOCRProvider) -> None:
    result = await provider.extract(b"fake-image")
    assert "Mock OCR result" in result.raw_text
    assert len(result.lines) == 3
    assert result.lines[0].text == "Mock OCR result"
    assert result.lines[1].text == "Hb: 12.5 mg/dL"
    assert result.provider == "mock"


@pytest.mark.anyio
async def test_preserves_raw_lines(provider: MockOCRProvider) -> None:
    result = await provider.extract(b"fake-image")
    assert result.raw_text == "\n".join(line.text for line in result.lines)


@pytest.mark.anyio
async def test_result_is_deterministic(provider: MockOCRProvider) -> None:
    first = await provider.extract(b"fake-image")
    second = await provider.extract(b"different-image")
    assert first.raw_text == second.raw_text
    assert first.provider == second.provider


@pytest.mark.anyio
async def test_rejects_empty_image(provider: MockOCRProvider) -> None:
    with pytest.raises(ValueError, match="image_bytes must not be empty"):
        await provider.extract(b"")


def test_does_not_require_ocr_libraries_or_credentials() -> None:
    provider = MockOCRProvider()
    assert provider.__class__.__module__ == "app.adapters.ocr.mock"
