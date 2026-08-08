"""Tests for the provider factory."""

import pytest

from app.adapters.factory import (
    UnknownProviderError,
    get_ocr_provider,
    get_speech_provider,
)
from app.adapters.ocr.mock import MockOCRProvider
from app.adapters.speech.mock import MockSpeechProvider


def test_get_speech_provider_returns_mock() -> None:
    provider = get_speech_provider("mock")
    assert isinstance(provider, MockSpeechProvider)


def test_get_ocr_provider_returns_mock() -> None:
    provider = get_ocr_provider("mock")
    assert isinstance(provider, MockOCRProvider)


def test_get_speech_provider_rejects_unknown() -> None:
    with pytest.raises(UnknownProviderError, match="Unknown speech provider"):
        get_speech_provider("unknown")


def test_get_ocr_provider_rejects_unknown() -> None:
    with pytest.raises(UnknownProviderError, match="Unknown OCR provider"):
        get_ocr_provider("unknown")
