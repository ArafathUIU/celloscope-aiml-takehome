"""Deterministic mock OCR provider."""

from app.models.document import OCRLine, OCRResult


class MockOCRProvider:
    """Mock OCR provider for development, testing, and Docker.

    This provider does not perform real OCR. It returns fixed, deterministic
    text so the application can run without credentials or OCR libraries.
    """

    async def extract(self, image_bytes: bytes) -> OCRResult:
        """Return a deterministic OCR result."""
        if not image_bytes:
            raise ValueError("image_bytes must not be empty")

        raw_lines = [
            "Mock OCR result",
            "Hb: 12.5 mg/dL",
            "WBC: 7,500 /uL",
        ]
        return OCRResult(
            raw_text="\n".join(raw_lines),
            lines=[OCRLine(text=line) for line in raw_lines],
            provider="mock",
        )
