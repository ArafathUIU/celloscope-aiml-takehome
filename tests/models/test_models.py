"""Tests for domain models."""

from app.models.document import OCRLine, OCRResult
from app.models.transcription import TranscriptionResult


def test_models_do_not_depend_on_fastapi() -> None:
    import app.models.document as document_module
    import app.models.transcription as transcription_module

    assert "fastapi" not in document_module.__dict__
    assert "fastapi" not in transcription_module.__dict__


def test_transcription_result_defaults() -> None:
    result = TranscriptionResult(transcript="hello", provider="test")
    assert result.transcript == "hello"
    assert result.provider == "test"
    assert result.language is None
    assert result.duration_seconds is None


def test_ocr_result_defaults() -> None:
    result = OCRResult(raw_text="raw", provider="test")
    assert result.raw_text == "raw"
    assert result.provider == "test"
    assert result.lines == []


def test_ocr_line_model() -> None:
    line = OCRLine(text="Hb: 12.5 mg/dL")
    assert line.text == "Hb: 12.5 mg/dL"
