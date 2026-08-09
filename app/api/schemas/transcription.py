"""API request/response schemas for transcription."""

from enum import Enum

from pydantic import BaseModel, Field


class SupportedLanguage(str, Enum):
    """Languages supported for explicit transcription requests."""

    EN = "en"
    BN = "bn"


class TranscriptionResponse(BaseModel):
    """Response returned by POST /api/v1/transcribe."""

    transcript: str = Field(
        ...,
        description="Transcribed text",
        examples=["This is the transcribed audio."],
    )
    language: str | None = Field(
        None,
        description="Detected or requested language code",
        examples=["en"],
    )
    duration: float | None = Field(
        None,
        description="Audio duration in seconds",
        examples=[12.5],
    )
    provider: str = Field(
        ...,
        description="Provider that produced the transcription",
        examples=["mock"],
    )
    no_speech: bool = Field(
        False,
        description="True when the audio contains no meaningful speech",
        examples=[False],
    )
