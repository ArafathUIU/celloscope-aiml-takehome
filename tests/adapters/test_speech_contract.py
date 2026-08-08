"""Tests for the speech provider abstraction."""

import pytest

from app.adapters.speech.base import SpeechProvider
from app.models.transcription import TranscriptionResult


class StubSpeechProvider:
    """Minimal implementation used to verify the contract."""

    async def transcribe(
        self,
        audio_bytes: bytes,
        language: str | None = None,
    ) -> TranscriptionResult:
        return TranscriptionResult(
            transcript="hello",
            language=language or "en",
            duration_seconds=1.0,
            provider="stub",
        )


def test_implementation_satisfies_protocol() -> None:
    provider = StubSpeechProvider()
    assert isinstance(provider, SpeechProvider)


@pytest.mark.anyio
async def test_implementation_can_transcribe() -> None:
    provider = StubSpeechProvider()
    result = await provider.transcribe(b"audio", language="bn")
    assert result.transcript == "hello"
    assert result.language == "bn"
    assert result.duration_seconds == 1.0
    assert result.provider == "stub"


def test_speech_provider_does_not_import_ai_libraries() -> None:
    import app.adapters.speech.base as speech_base

    forbidden = {"faster_whisper", "openai", "sarvam", "torch", "transformers"}
    module_names = set(speech_base.__dict__.keys())
    assert not forbidden.intersection(module_names)


def test_transcription_result_validates() -> None:
    result = TranscriptionResult(
        transcript="test",
        language="en",
        duration_seconds=2.5,
        provider="test-provider",
    )
    assert result.provider == "test-provider"
