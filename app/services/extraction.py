"""Lab-report extraction service orchestration."""

from __future__ import annotations

import cv2
import numpy as np

from app.adapters.extraction.base import LabReportExtractor
from app.adapters.ocr.base import OCRProvider
from app.models.document import ExtractionResult, OCRResult
from app.preprocessing.operations import AdaptiveThreshold, Deskew
from app.preprocessing.pipeline import PreprocessingPipeline
from app.services.pdf import pdf_to_images


def _build_default_pipeline() -> PreprocessingPipeline:
    """Return the default document preprocessing pipeline.

    Deskew and adaptive thresholding are conservative, deterministic
    operations that improve OCR on photographed/skewed documents without
    removing information required for text recognition.
    """
    return PreprocessingPipeline([Deskew(), AdaptiveThreshold()])


def _to_bgr_bytes(image: np.ndarray) -> bytes:
    """Encode an image array back to PNG bytes as a 3-channel BGR image.

    PaddleOCR 3.x's document preprocessor requires 3-channel input, so any
    grayscale output from preprocessing is converted back to BGR before OCR.
    """
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode preprocessed image")
    return encoded.tobytes()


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
        preprocessing: PreprocessingPipeline | None = None,
        preprocess: bool = False,
    ) -> None:
        self.ocr_provider = ocr_provider
        self.extractor = extractor
        self.preprocessing = preprocessing or _build_default_pipeline()
        self.preprocess = preprocess

    @property
    def preprocessing_operations(self) -> list[str]:
        """Return the names of the configured preprocessing operations."""
        return [op.name for op in self.preprocessing.operations]

    def _preprocess_bytes(self, image_bytes: bytes) -> bytes:
        """Run the preprocessing pipeline and return re-encoded image bytes.

        Returns the original bytes unchanged when ``preprocess`` is disabled.
        """
        if not self.preprocess or not self.preprocessing.operations:
            return image_bytes

        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode image bytes for preprocessing")

        preprocessed = self.preprocessing.apply(image)
        return _to_bgr_bytes(preprocessed.image)

    def _preprocess_array(self, image: np.ndarray) -> np.ndarray:
        """Run the preprocessing pipeline on an image array, if enabled.

        Returns the input unchanged when preprocessing is disabled.
        """
        if not self.preprocess or not self.preprocessing.operations:
            return image
        return self.preprocessing.apply(image).image

    async def extract(self, image_bytes: bytes) -> ExtractionResult:
        """Run OCR on ``image_bytes`` and extract a structured lab report."""
        if not image_bytes:
            raise ValueError("image_bytes must not be empty")

        prepared = self._preprocess_bytes(image_bytes)
        ocr_result = await self.ocr_provider.extract(prepared)
        return await self.extractor.extract(ocr_result)

    async def extract_pdf(self, pdf_bytes: bytes) -> ExtractionResult:
        """Render PDF pages to images, OCR each page, and extract a report.

        Each page is preprocessed (when enabled) and passed through the OCR
        provider. The merged OCR result preserves line order across pages and
        is then handed to the extractor.
        """
        if not pdf_bytes:
            raise ValueError("pdf_bytes must not be empty")

        pages = pdf_to_images(pdf_bytes)
        all_lines: list = []
        all_text: list[str] = []
        provider_name = "unknown"

        for page in pages:
            prepared = self._preprocess_array(page)
            page_result = await self.ocr_provider.extract(_to_bgr_bytes(prepared))
            all_lines.extend(page_result.lines)
            if page_result.raw_text:
                all_text.append(page_result.raw_text)
            provider_name = page_result.provider

        merged = OCRResult(
            raw_text="\n".join(all_text),
            lines=all_lines,
            provider=provider_name,
        )
        return await self.extractor.extract(merged)
