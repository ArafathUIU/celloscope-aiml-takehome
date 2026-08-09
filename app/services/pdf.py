"""PDF page rendering for the document extraction pipeline.

Renders PDF pages to BGR numpy arrays (the format expected by the OpenCV
preprocessing operations and by the PaddleOCR provider). PyMuPDF is used
because it ships self-contained wheels with no system-level PDF tooling
(no Poppler) and works on Windows and Linux alike.
"""

from __future__ import annotations

import numpy as np

from app.core.exceptions import ProviderError

DEFAULT_RENDER_DPI = 200


class PDFRenderError(ValueError):
    """Raised when a PDF cannot be opened or rendered."""


def pdf_to_images(pdf_bytes: bytes, dpi: int = DEFAULT_RENDER_DPI) -> list[np.ndarray]:
    """Render every page of ``pdf_bytes`` to a BGR ``numpy`` array.

    Args:
        pdf_bytes: Raw PDF file bytes.
        dpi: Rendering resolution; 200 DPI is a good balance for OCR on
            printed lab reports.

    Returns:
        A list of pages, each a ``(height, width, 3)`` uint8 BGR image.

    Raises:
        ValueError: If ``pdf_bytes`` is empty.
        PDFRenderError: If the PDF cannot be opened or rendered.
    """
    if not pdf_bytes:
        raise ValueError("pdf_bytes must not be empty")

    try:
        import pymupdf  # PyMuPDF, lazy so the module imports without it installed
    except ImportError as exc:
        raise ProviderError(
            "PyMuPDF is not installed. Install it with: pip install pymupdf"
        ) from exc

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFRenderError(f"Could not open PDF: {exc}") from exc

    try:
        pages: list[np.ndarray] = []
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            matrix = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)
            pixmap = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB)
            image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width, pixmap.n
            )
            if image.ndim == 3 and image.shape[2] == 4:
                image = image[:, :, :3]
            if image.shape[2] != 3:
                raise PDFRenderError(
                    f"Unexpected pixmap channel count: {image.shape[2]}"
                )
            # PyMuPDF renders RGB; convert to BGR for the OCR pipeline.
            pages.append(image[:, :, ::-1].copy())
        if not pages:
            raise PDFRenderError("PDF contains no renderable pages")
        return pages
    finally:
        document.close()
