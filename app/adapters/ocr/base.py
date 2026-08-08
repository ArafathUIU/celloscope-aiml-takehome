"""OCR provider abstraction."""

from typing import Protocol, runtime_checkable

from app.models.document import OCRResult


@runtime_checkable
class OCRProvider(Protocol):
    """Protocol for optical character recognition providers.

    Implementations may be real providers (e.g. PaddleOCR, cloud vision) or
    mock providers used for testing and local development. The protocol keeps
    the service layer independent of any concrete OCR library.
    """

    async def extract(self, image_bytes: bytes) -> OCRResult:
        """Extract raw text from an image.

        Args:
            image_bytes: Raw image file bytes.

        Returns:
            A domain-level OCR result preserving the raw extracted text.
        """
        ...
