"""Tests for the transcription service."""

import pytest

from app.adapters.speech.mock import MockSpeechProvider
from app.core.exceptions import ProviderError
from app.models.transcription import TranscriptionResult
from app.services.transcription import TranscriptionService


@pytest.fixture
def service() -> TranscriptionService:
    return TranscriptionService(MockSpeechProvider())


def test_service_depends_on_speech_provider_protocol(service: TranscriptionService) -> None:
    assert service.provider is not None


@pytest.mark.anyio
async def test_service_calls_provider_and_returns_result(service: TranscriptionService) -> None:
    result = await service.transcribe(b"fake-audio", language="bn")
    assert isinstance(result, TranscriptionResult)
    assert result.transcript == "Mock transcription result"
    assert result.language == "bn"
    assert result.provider == "mock"


@pytest.mark.anyio
async def test_service_passes_language_argument(service: TranscriptionService) -> None:
    result = await service.transcribe(b"fake-audio", language="en")
    assert result.language == "en"


@pytest.mark.anyio
async def test_service_preserves_provider_metadata(service: TranscriptionService) -> None:
    result = await service.transcribe(b"fake-audio")
    assert result.provider == "mock"
    assert result.duration_seconds == 0.0


@pytest.mark.anyio
async def test_service_propagates_provider_errors() -> None:
    class FailingProvider:
        async def transcribe(self, audio_bytes: bytes, language: str | None = None) -> TranscriptionResult:
            raise ProviderError("provider failed")

    service = TranscriptionService(FailingProvider())  # type: ignore[arg-type]
    with pytest.raises(ProviderError, match="provider failed"):
        await service.transcribe(b"fake-audio")


@pytest.mark.anyio
async def test_service_rejects_empty_audio(service: TranscriptionService) -> None:
    with pytest.raises(ValueError, match="audio_bytes must not be empty"):
        await service.transcribe(b"")


def test_service_does_not_import_concrete_providers_or_fastapi() -> None:
    import app.services.transcription as transcription_module

    forbidden = {
        "faster_whisper",
        "FasterWhisperProvider",
        "openai",
        "sarvam",
        "fastapi",
        "UploadFile",
        "HTTPException",
    }
    module_names = set(transcription_module.__dict__.keys())
    assert not forbidden.intersection(module_names)


@pytest.mark.anyio
async def test_service_propagates_no_speech_flag(service: TranscriptionService) -> None:
    result = await service.transcribe(bytes(10))
    assert result.no_speech is True
    assert result.transcript == ""


@pytest.mark.anyio
async def test_service_preserves_no_speech_false_for_speech(service: TranscriptionService) -> None:
    result = await service.transcribe(b"fake-audio")
    assert result.no_speech is False
