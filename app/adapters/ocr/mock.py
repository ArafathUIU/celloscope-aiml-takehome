"""Deterministic mock OCR provider."""

from app.models.document import OCRLine, OCRResult


class MockOCRProvider:
    """Mock OCR provider for development, testing, and Docker.

    This provider does not perform real OCR. It returns fixed, deterministic
    text so the application can run without credentials or OCR libraries.
    """

    def __init__(self, raw_lines: list[str] | None = None) -> None:
        # ``None`` selects the deterministic default fixture; an explicit empty
        # list is honoured so empty-OCR scenarios are testable.
        self.raw_lines = raw_lines if raw_lines is not None else [
            "Mock OCR result",
            "Hb: 12.5 mg/dL",
            "WBC: 7,500 /uL",
        ]

    async def extract(self, image_bytes: bytes) -> OCRResult:
        """Return a deterministic OCR result."""
        if not image_bytes:
            raise ValueError("image_bytes must not be empty")

        return OCRResult(
            raw_text="\n".join(self.raw_lines),
            lines=[OCRLine(text=line) for line in self.raw_lines],
            provider="mock",
        )
