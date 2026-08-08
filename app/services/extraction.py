"""Lab-report extraction service orchestration."""

from app.adapters.extraction.base import LabReportExtractor
from app.adapters.ocr.base import OCRProvider
from app.models.document import ExtractionResult


class ExtractionService:
    """Application service that orchestrates OCR and lab-report extraction.

    The service depends on the ``OCRProvider`` and ``LabReportExtractor``
    protocols, not on concrete implementations. This allows the same service to
    work with mocks, deterministic parsers, or future LLM-based extractors.
    """

    def __init__(
        self,
        ocr_provider: OCRProvider,
        extractor: LabReportExtractor,
    ) -> None:
        self.ocr_provider = ocr_provider
        self.extractor = extractor

    async def extract(self, image_bytes: bytes) -> ExtractionResult:
        """Run OCR on ``image_bytes`` and extract a structured lab report."""
        if not image_bytes:
            raise ValueError("image_bytes must not be empty")

        ocr_result = await self.ocr_provider.extract(image_bytes)
        return await self.extractor.extract(ocr_result)
