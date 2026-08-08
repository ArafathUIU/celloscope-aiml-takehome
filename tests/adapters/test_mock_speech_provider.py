"""Tests for the mock speech provider."""

import pytest

from app.adapters.speech.base import SpeechProvider
from app.adapters.speech.mock import MockSpeechProvider


@pytest.fixture
def provider() -> MockSpeechProvider:
    return MockSpeechProvider()


def test_satisfies_protocol(provider: MockSpeechProvider) -> None:
    assert isinstance(provider, SpeechProvider)


@pytest.mark.anyio
async def test_returns_valid_domain_result(provider: MockSpeechProvider) -> None:
    result = await provider.transcribe(b"fake-audio", language="bn")
    assert result.transcript == "Mock transcription result"
    assert result.language == "bn"
    assert result.duration_seconds == 0.0
    assert result.provider == "mock"


@pytest.mark.anyio
async def test_result_is_deterministic(provider: MockSpeechProvider) -> None:
    first = await provider.transcribe(b"fake-audio")
    second = await provider.transcribe(b"different-audio")
    assert first.transcript == second.transcript
    assert first.provider == second.provider


@pytest.mark.anyio
async def test_uses_auto_when_language_not_provided(provider: MockSpeechProvider) -> None:
    result = await provider.transcribe(b"fake-audio")
    assert result.language == "auto"


@pytest.mark.anyio
async def test_rejects_empty_audio(provider: MockSpeechProvider) -> None:
    with pytest.raises(ValueError, match="audio_bytes must not be empty"):
        await provider.transcribe(b"")


def test_does_not_require_credentials_or_model() -> None:
    provider = MockSpeechProvider()
    assert provider.__class__.__module__ == "app.adapters.speech.mock"


@pytest.mark.anyio
async def test_silence_bytes_mark_no_speech(provider: MockSpeechProvider) -> None:
    result = await provider.transcribe(bytes(10))
    assert result.no_speech is True
    assert result.transcript == ""
    assert result.provider == "mock"


@pytest.mark.anyio
async def test_normal_audio_does_not_mark_no_speech(provider: MockSpeechProvider) -> None:
    result = await provider.transcribe(b"fake-audio")
    assert result.no_speech is False
    assert result.transcript == "Mock transcription result"
