"""Tests for the provider factory."""

from unittest.mock import patch

import pytest

from app.adapters.extraction.base import LabReportExtractor
from app.adapters.extraction.deterministic import DeterministicLabReportExtractor
from app.adapters.factory import (
    UnknownProviderError,
    build_extraction_provider,
    build_ocr_provider,
    build_speech_provider,
    get_extraction_provider,
    get_ocr_provider,
    get_speech_provider,
)
from app.adapters.ocr.mock import MockOCRProvider
from app.adapters.ocr.paddle_ocr import PaddleOCRProvider
from app.adapters.speech.base import SpeechProvider
from app.adapters.speech.faster_whisper import FasterWhisperProvider
from app.adapters.speech.mock import MockSpeechProvider
from app.core.config import Settings


def test_get_speech_provider_returns_mock() -> None:
    provider = get_speech_provider("mock")
    assert isinstance(provider, MockSpeechProvider)


def test_get_ocr_provider_returns_mock() -> None:
    provider = get_ocr_provider("mock")
    assert isinstance(provider, MockOCRProvider)


def test_get_ocr_provider_returns_paddleocr() -> None:
    provider = get_ocr_provider("paddleocr")
    assert isinstance(provider, PaddleOCRProvider)


def test_get_speech_provider_rejects_unknown() -> None:
    with pytest.raises(UnknownProviderError, match="Unknown speech provider"):
        get_speech_provider("unknown")


def test_get_ocr_provider_rejects_unknown() -> None:
    with pytest.raises(UnknownProviderError, match="Unknown OCR provider"):
        get_ocr_provider("unknown")


def test_build_speech_provider_returns_mock_for_mock_config() -> None:
    settings = Settings(SPEECH_PROVIDER="mock")
    provider = build_speech_provider(settings)
    assert isinstance(provider, MockSpeechProvider)
    assert isinstance(provider, SpeechProvider)


def test_build_speech_provider_returns_faster_whisper_for_faster_whisper_config() -> None:
    settings = Settings(
        SPEECH_PROVIDER="faster-whisper",
        WHISPER_MODEL_SIZE="tiny",
        WHISPER_DEVICE="cpu",
        WHISPER_COMPUTE_TYPE="int8",
    )
    provider = build_speech_provider(settings)
    assert isinstance(provider, FasterWhisperProvider)
    assert provider.model_size == "tiny"
    assert provider.device == "cpu"
    assert provider.compute_type == "int8"
    assert isinstance(provider, SpeechProvider)


def test_build_speech_provider_uses_default_whisper_config() -> None:
    settings = Settings(SPEECH_PROVIDER="faster-whisper")
    provider = build_speech_provider(settings)
    assert isinstance(provider, FasterWhisperProvider)
    assert provider.model_size == "large-v3"
    assert provider.device == "cpu"
    assert provider.compute_type == "int8"


def test_build_speech_provider_mock_does_not_load_whisper_model() -> None:
    settings = Settings(SPEECH_PROVIDER="mock")
    with patch("app.adapters.factory.FasterWhisperProvider") as mock_fw:
        provider = build_speech_provider(settings)
    assert isinstance(provider, MockSpeechProvider)
    mock_fw.assert_not_called()


def test_get_extraction_provider_returns_deterministic() -> None:
    provider = get_extraction_provider("deterministic")
    assert isinstance(provider, DeterministicLabReportExtractor)


def test_get_extraction_provider_rejects_unknown() -> None:
    with pytest.raises(UnknownProviderError, match="Unknown extraction provider"):
        get_extraction_provider("unknown")


def test_build_extraction_provider_returns_deterministic_for_default_config() -> None:
    settings = Settings()
    provider = build_extraction_provider(settings)
    assert isinstance(provider, DeterministicLabReportExtractor)
    assert isinstance(provider, LabReportExtractor)


def test_build_ocr_provider_returns_mock_for_default_config() -> None:
    settings = Settings()
    provider = build_ocr_provider(settings)
    assert isinstance(provider, MockOCRProvider)


def test_build_ocr_provider_returns_paddleocr_when_configured() -> None:
    settings = Settings(OCR_PROVIDER="paddleocr")
    provider = build_ocr_provider(settings)
    assert isinstance(provider, PaddleOCRProvider)
