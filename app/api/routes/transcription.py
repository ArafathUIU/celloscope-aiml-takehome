"""Transcription API routes."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.schemas.error import ErrorResponse
from app.api.schemas.transcription import SupportedLanguage, TranscriptionResponse
from app.core.config import settings
from app.core.exceptions import ProviderError
from app.services.transcription import TranscriptionService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["transcription"])

SUPPORTED_AUDIO_CONTENT_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/x-m4a",
    "audio/ogg",
    "audio/webm",
    "audio/flac",
}

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".webm", ".flac"}


def _is_supported_audio(filename: str | None, content_type: str | None) -> bool:
    """Return True if the uploaded file looks like a supported audio file."""
    content_type_ok = content_type is not None and content_type.lower() in SUPPORTED_AUDIO_CONTENT_TYPES
    extension_ok = filename is not None and any(
        filename.lower().endswith(ext) for ext in SUPPORTED_AUDIO_EXTENSIONS
    )
    return content_type_ok or extension_ok


def get_transcription_service() -> TranscriptionService:
    """Build the transcription service from application settings.

    This dependency is evaluated per request. It resolves the configured
    SpeechProvider and injects it into the service.
    """
    from app.adapters.factory import build_speech_provider

    provider = build_speech_provider(settings)
    return TranscriptionService(provider)


@router.post(
    "/transcribe",
    response_model=TranscriptionResponse,
    summary="Transcribe an audio file",
    description=(
        "Transcribe an uploaded audio file.\n\n"
        "**Supported audio formats:** WAV, MP3, M4A, MP4, OGG, WEBM, FLAC.\n\n"
        "**Size limit:** files must not exceed 25 MB.\n\n"
        "**Language:** pass `en` or `bn` as a hint, or omit the field to "
        "auto-detect the language.\n\n"
        "**No-speech behavior:** if the audio contains no meaningful speech, "
        "the endpoint still returns `200` with an empty `transcript` and "
        "`no_speech=true`."
    ),
    responses={
        status.HTTP_200_OK: {
            "model": TranscriptionResponse,
            "description": "Successful transcription",
        },
        status.HTTP_400_BAD_REQUEST: {
            "model": ErrorResponse,
            "description": (
                "Unsupported audio format or empty audio file. The `detail` "
                "field explains the specific validation failure."
            ),
        },
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "model": ErrorResponse,
            "description": "Audio file exceeds the 25 MB size limit.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": ErrorResponse,
            "description": "The transcription provider is unavailable or failed.",
        },
    },
)
async def transcribe_audio(
    audio: Annotated[
        UploadFile,
        File(
            description=(
                "Audio file to transcribe. Supported formats: WAV, MP3, M4A, "
                "MP4, OGG, WEBM, FLAC. Maximum size 25 MB."
            )
        ),
    ],
    service: Annotated[TranscriptionService, Depends(get_transcription_service)],
    language: Annotated[
        SupportedLanguage | None,
        Form(description="Language hint: en, bn, or auto"),
    ] = None,
) -> TranscriptionResponse:
    """Transcribe an uploaded audio file."""
    if not _is_supported_audio(audio.filename, audio.content_type):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported audio format",
        )

    audio_bytes = await audio.read()

    max_size_bytes = settings.MAX_AUDIO_FILE_SIZE_MB * 1024 * 1024
    if len(audio_bytes) > max_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Audio file exceeds {settings.MAX_AUDIO_FILE_SIZE_MB} MB limit",
        )

    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio file is empty",
        )

    try:
        result = await service.transcribe(
            audio_bytes,
            language=language.value if language else None,
        )
    except ProviderError as exc:
        logger.error("Transcription provider failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Transcription service unavailable",
        ) from exc

    return TranscriptionResponse(
        transcript=result.transcript,
        language=result.language,
        duration=result.duration_seconds,
        provider=result.provider,
        no_speech=result.no_speech,
    )
