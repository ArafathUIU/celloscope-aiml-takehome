"""Domain models for speech transcription."""

from pydantic import BaseModel, Field


class TranscriptionResult(BaseModel):
    """Result of a speech-to-text transcription."""

    transcript: str = Field(..., description="Transcribed text")
    language: str | None = Field(None, description="Detected or requested language code (e.g. en, bn)")
    duration_seconds: float | None = Field(None, description="Audio duration in seconds")
    provider: str = Field(..., description="Name of the provider that produced the result")
    no_speech: bool = Field(False, description="True when the audio contains no meaningful speech")
