"""Provider factory.

Resolves concrete provider implementations from configuration strings.
Services depend on the provider protocols and use this factory only at
composition time.
"""

from app.adapters.extraction.base import LabReportExtractor
from app.adapters.extraction.deterministic import DeterministicLabReportExtractor
from app.adapters.ocr.base import OCRProvider
from app.adapters.ocr.mock import MockOCRProvider
from app.adapters.ocr.paddle_ocr import PaddleOCRProvider
from app.adapters.speech.base import SpeechProvider
from app.adapters.speech.faster_whisper import FasterWhisperProvider
from app.adapters.speech.mock import MockSpeechProvider
from app.core.config import Settings
from app.services.extraction import ExtractionService


class UnknownProviderError(ValueError):
    """Raised when a configured provider is not supported."""


def get_speech_provider(provider_name: str) -> SpeechProvider:
    """Return a speech provider for the given configuration value."""
    if provider_name == "mock":
        return MockSpeechProvider()
    raise UnknownProviderError(f"Unknown speech provider: {provider_name}")


def build_speech_provider(settings: Settings) -> SpeechProvider:
    """Build a speech provider from typed application settings.

    This is the composition-time entry point. It reads SPEECH_PROVIDER and
    passes provider-specific configuration to the chosen adapter without
    exposing those details to services or routes.
    """
    if settings.SPEECH_PROVIDER == "mock":
        return MockSpeechProvider()
    if settings.SPEECH_PROVIDER == "faster-whisper":
        return FasterWhisperProvider(
            model_size=settings.WHISPER_MODEL_SIZE,
            device=settings.WHISPER_DEVICE,
            compute_type=settings.WHISPER_COMPUTE_TYPE,
        )
    raise UnknownProviderError(f"Unknown speech provider: {settings.SPEECH_PROVIDER}")


def get_ocr_provider(provider_name: str) -> OCRProvider:
    """Return an OCR provider for the given configuration value."""
    if provider_name == "mock":
        return MockOCRProvider()
    if provider_name == "paddleocr":
        return PaddleOCRProvider()
    raise UnknownProviderError(f"Unknown OCR provider: {provider_name}")


def build_ocr_provider(settings: Settings) -> OCRProvider:
    """Build an OCR provider from typed application settings."""
    return get_ocr_provider(settings.OCR_PROVIDER)


def get_extraction_provider(provider_name: str) -> LabReportExtractor:
    """Return a lab-report extractor for the given configuration value."""
    if provider_name == "deterministic":
        return DeterministicLabReportExtractor()
    raise UnknownProviderError(f"Unknown extraction provider: {provider_name}")


def build_extraction_provider(settings: Settings) -> LabReportExtractor:
    """Build a lab-report extractor from typed application settings."""
    return get_extraction_provider(settings.EXTRACTION_PROVIDER)


def build_extraction_service(settings: Settings) -> ExtractionService:
    """Build the extraction service with the configured OCR + extractor.

    This is the composition-time entry point for the document extraction
    pipeline (``POST /api/v1/documents/extract``). It wires the configured OCR
    provider, the deterministic extractor, and the optional preprocessing stage.
    """
    return ExtractionService(
        ocr_provider=build_ocr_provider(settings),
        extractor=build_extraction_provider(settings),
        preprocess=settings.DOCUMENT_PREPROCESS,
    )
