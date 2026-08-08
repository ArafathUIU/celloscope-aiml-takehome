"""Transcription service orchestration."""

from app.adapters.speech.base import SpeechProvider
from app.models.transcription import TranscriptionResult


class TranscriptionService:
    """Application service that orchestrates speech transcription.

    The service depends on the ``SpeechProvider`` protocol, not on any
    concrete provider implementation. This allows the same service to work
    with mocks, faster-whisper, or any future adapter without modification.
    """

    def __init__(self, provider: SpeechProvider) -> None:
        self.provider = provider

    async def transcribe(
        self,
        audio_bytes: bytes,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe audio using the injected provider."""
        if not audio_bytes:
            raise ValueError("audio_bytes must not be empty")
        return await self.provider.transcribe(audio_bytes, language=language)
