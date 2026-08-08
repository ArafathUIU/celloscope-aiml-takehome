"""Speech transcription adapters."""

from app.adapters.speech.base import SpeechProvider
from app.adapters.speech.mock import MockSpeechProvider

__all__ = ["MockSpeechProvider", "SpeechProvider"]
