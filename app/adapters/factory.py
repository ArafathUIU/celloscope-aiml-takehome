"""Provider factory.

Resolves concrete provider implementations from configuration strings.
Services depend on the provider protocols and use this factory only at
composition time.
"""

from app.adapters.ocr.base import OCRProvider
from app.adapters.ocr.mock import MockOCRProvider
from app.adapters.speech.base import SpeechProvider
from app.adapters.speech.mock import MockSpeechProvider


class UnknownProviderError(ValueError):
    """Raised when a configured provider is not supported."""


def get_speech_provider(provider_name: str) -> SpeechProvider:
    """Return a speech provider for the given configuration value."""
    if provider_name == "mock":
        return MockSpeechProvider()
    raise UnknownProviderError(f"Unknown speech provider: {provider_name}")


def get_ocr_provider(provider_name: str) -> OCRProvider:
    """Return an OCR provider for the given configuration value."""
    if provider_name == "mock":
        return MockOCRProvider()
    raise UnknownProviderError(f"Unknown OCR provider: {provider_name}")
