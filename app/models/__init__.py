"""Domain models."""

from app.models.document import OCRLine, OCRResult
from app.models.transcription import TranscriptionResult

__all__ = ["OCRLine", "OCRResult", "TranscriptionResult"]
