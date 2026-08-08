"""Transcription API routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.schemas.transcription import TranscriptionResponse
from app.core.config import settings
from app.services.transcription import TranscriptionService

router = APIRouter(prefix="/api/v1", tags=["transcription"])


def get_transcription_service() -> TranscriptionService:
    """Build the transcription service from application settings.

    This dependency is evaluated per request. It resolves the configured
    SpeechProvider and injects it into the service.
    """
    from app.adapters.factory import build_speech_provider

    provider = build_speech_provider(settings)
    return TranscriptionService(provider)


@router.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    audio: Annotated[UploadFile, File(description="Audio file to transcribe")],
    service: Annotated[TranscriptionService, Depends(get_transcription_service)],
    language: Annotated[str | None, Form(description="Language hint: en, bn, or auto")] = None,
) -> TranscriptionResponse:
    """Transcribe an uploaded audio file."""
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio file is empty",
        )

    result = await service.transcribe(audio_bytes, language=language)
    return TranscriptionResponse(
        transcript=result.transcript,
        language=result.language,
        duration=result.duration_seconds,
        provider=result.provider,
    )
