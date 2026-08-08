"""Deterministic mock speech provider."""

from app.models.transcription import TranscriptionResult


class MockSpeechProvider:
    """Mock speech-to-text provider for development, testing, and Docker.

    This provider does not perform real transcription. It returns a fixed,
    deterministic result so the application can run without credentials or
    AI model downloads.
    """

    async def transcribe(
        self,
        audio_bytes: bytes,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Return a deterministic transcription result."""
        if not audio_bytes:
            raise ValueError("audio_bytes must not be empty")

        # All-zero bytes simulate silence/no-speech for deterministic testing.
        no_speech = all(byte == 0 for byte in audio_bytes)
        return TranscriptionResult(
            transcript="" if no_speech else "Mock transcription result",
            language=language or "auto",
            duration_seconds=0.0,
            provider="mock",
            no_speech=no_speech,
        )
