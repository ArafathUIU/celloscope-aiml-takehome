"""API request/response schemas for transcription."""

from enum import Enum

from pydantic import BaseModel, Field


class SupportedLanguage(str, Enum):
    """Languages supported for explicit transcription requests."""

    EN = "en"
    BN = "bn"


class TranscriptionResponse(BaseModel):
    """Response returned by POST /api/v1/transcribe."""

    transcript: str = Field(..., description="Transcribed text")
    language: str | None = Field(None, description="Detected or requested language code")
    duration: float | None = Field(None, description="Audio duration in seconds")
    provider: str = Field(..., description="Provider that produced the transcription")
    no_speech: bool = Field(False, description="True when the audio contains no meaningful speech")
