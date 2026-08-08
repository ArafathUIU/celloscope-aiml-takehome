"""API request/response schemas for transcription."""

from pydantic import BaseModel, Field


class TranscriptionResponse(BaseModel):
    """Response returned by POST /api/v1/transcribe."""

    transcript: str = Field(..., description="Transcribed text")
    language: str | None = Field(None, description="Detected or requested language code")
    duration: float | None = Field(None, description="Audio duration in seconds")
    provider: str = Field(..., description="Provider that produced the transcription")
