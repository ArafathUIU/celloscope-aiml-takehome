"""Speech-to-text provider abstraction."""

from typing import Protocol, runtime_checkable

from app.models.transcription import TranscriptionResult


@runtime_checkable
class SpeechProvider(Protocol):
    """Protocol for speech transcription providers.

    Implementations may be real providers (e.g. faster-whisper, Sarvam) or
    mock providers used for testing and local development. The protocol keeps
    the service layer independent of any concrete provider.
    """

    async def transcribe(
        self,
        audio_bytes: bytes,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe audio to text.

        Args:
            audio_bytes: Raw audio file bytes.
            language: Optional language hint (e.g. "en", "bn"). None means
                auto-detection.

        Returns:
            A domain-level transcription result.
        """
        ...
