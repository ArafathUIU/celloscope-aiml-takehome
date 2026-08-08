"""OCR adapters."""

from app.adapters.ocr.base import OCRProvider
from app.adapters.ocr.mock import MockOCRProvider

__all__ = ["MockOCRProvider", "OCRProvider"]
