"""Tests for the PaddleOCR provider adapter."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.adapters.ocr.base import OCRProvider
from app.adapters.ocr.paddle_ocr import PaddleOCRProvider
from app.core.exceptions import ProviderError


@pytest.fixture
def provider() -> PaddleOCRProvider:
    return PaddleOCRProvider()


@pytest.fixture
def sample_image_bytes(fixtures_dir: Path) -> bytes:
    return (fixtures_dir / "clean.png").read_bytes()


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent.parent.parent / "testdata" / "preprocessing"


def test_satisfies_protocol(provider: PaddleOCRProvider) -> None:
    assert isinstance(provider, OCRProvider)


def test_rejects_empty_image(provider: PaddleOCRProvider) -> None:
    with pytest.raises(ValueError, match="image_bytes must not be empty"):
        # pylint: disable=protected-access
        provider._decode_image(b"")


def test_rejects_invalid_image_bytes(provider: PaddleOCRProvider) -> None:
    with pytest.raises(ValueError, match="Could not decode image bytes"):
        # pylint: disable=protected-access
        provider._decode_image(b"not-an-image")


@pytest.mark.anyio
async def test_extract_returns_ocr_result(provider: PaddleOCRProvider, sample_image_bytes: bytes) -> None:
    fake_page = {
        "rec_texts": ["Hb: 12.5 mg/dL"],
        "rec_scores": [0.95],
        "dt_polys": [[[10.0, 10.0], [100.0, 10.0], [100.0, 30.0], [10.0, 30.0]]],
    }
    mock_ocr = MagicMock()
    mock_ocr.predict.return_value = [fake_page]
    provider._ocr = mock_ocr

    result = await provider.extract(sample_image_bytes)

    assert result.provider == "paddleocr"
    assert "Hb: 12.5 mg/dL" in result.raw_text
    assert len(result.lines) == 1
    assert result.lines[0].text == "Hb: 12.5 mg/dL"
    assert result.lines[0].confidence == pytest.approx(0.95)
    assert result.lines[0].box == [[10.0, 10.0], [100.0, 10.0], [100.0, 30.0], [10.0, 30.0]]


@pytest.mark.anyio
async def test_extract_populates_confidence_and_box_from_flat_rec_boxes(
    provider: PaddleOCRProvider,
    sample_image_bytes: bytes,
) -> None:
    fake_page = {
        "rec_texts": ["Glucose: 95 mg/dL"],
        "rec_scores": [0.88],
        "rec_boxes": [[0.0, 10.0, 200.0, 30.0]],
    }
    mock_ocr = MagicMock()
    mock_ocr.predict.return_value = [fake_page]
    provider._ocr = mock_ocr

    result = await provider.extract(sample_image_bytes)

    assert result.lines[0].confidence == pytest.approx(0.88)
    assert result.lines[0].box == [[0.0, 10.0], [200.0, 10.0], [200.0, 30.0], [0.0, 30.0]]


def test_ocr_result_to_lines_orders_by_vertical_position(provider: PaddleOCRProvider) -> None:
    pages = [
        {
            "rec_texts": ["Second line", "First line"],
            "rec_scores": [0.9, 0.9],
            "dt_polys": [
                [[0.0, 50.0], [100.0, 50.0], [100.0, 70.0], [0.0, 70.0]],
                [[0.0, 10.0], [100.0, 10.0], [100.0, 30.0], [0.0, 30.0]],
            ],
        }
    ]

    lines = provider._ocr_result_to_lines(pages)

    assert lines == ["First line", "Second line"]


def test_ocr_result_to_lines_supports_legacy_2x_format(provider: PaddleOCRProvider) -> None:
    page_detections = [
        [
            [[0.0, 10.0], [100.0, 10.0], [100.0, 30.0], [0.0, 30.0]],
            ("Legacy line", 0.9),
        ],
    ]

    lines = provider._ocr_result_to_lines([page_detections])

    assert lines == ["Legacy line"]


def test_ocr_result_to_lines_handles_empty_result(provider: PaddleOCRProvider) -> None:
    assert provider._ocr_result_to_lines([]) == []
    assert provider._ocr_result_to_lines([[]]) == []
    assert provider._ocr_result_to_lines(None) == []  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_extract_propagates_provider_error_on_ocr_failure(
    provider: PaddleOCRProvider,
    sample_image_bytes: bytes,
) -> None:
    mock_ocr = MagicMock()
    mock_ocr.predict.side_effect = RuntimeError("model failed")
    provider._ocr = mock_ocr

    with pytest.raises(ProviderError, match="OCR extraction failed"):
        await provider.extract(sample_image_bytes)


def test_ocr_property_raises_provider_error_when_paddleocr_not_installed(
    monkeypatch: pytest.MonkeyPatch,
    provider: PaddleOCRProvider,
) -> None:
    monkeypatch.setitem(sys.modules, "paddleocr", None)

    with pytest.raises(ProviderError, match="PaddleOCR is not installed"):
        _ = provider.ocr


@pytest.mark.integration
@pytest.mark.anyio
async def test_paddleocr_integration(sample_image_bytes: bytes) -> None:
    """Real PaddleOCR integration test. Skipped when paddleocr is not installed."""
    paddleocr = pytest.importorskip("paddleocr")
    _ = paddleocr  # silence unused import warning

    provider = PaddleOCRProvider(show_log=False)
    result = await provider.extract(sample_image_bytes)

    assert result.provider == "paddleocr"
    assert isinstance(result.raw_text, str)
    assert isinstance(result.lines, list)
    # The clean.png fixture is a rendered lab report; verify the core content
    # that downstream extraction depends on.
    assert "13.5" in result.raw_text
    assert "g/dL" in result.raw_text
    assert "Complete Blood Count" in result.raw_text
    assert "4.5" in result.raw_text
