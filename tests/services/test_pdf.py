"""Tests for the PDF page renderer."""

from pathlib import Path

import pytest

from app.services.pdf import PDFRenderError, pdf_to_images


@pytest.fixture
def documents_dir() -> Path:
    return Path(__file__).parent.parent.parent / "testdata" / "documents"


def test_renders_lab_report_pdf_to_bgr_pages(documents_dir: Path) -> None:
    pdf_bytes = (documents_dir / "lab_report.pdf").read_bytes()

    pages = pdf_to_images(pdf_bytes)

    assert len(pages) == 1
    page = pages[0]
    assert page.ndim == 3
    assert page.shape[2] == 3
    assert page.dtype.name == "uint8"
    assert page.shape[0] > 0 and page.shape[1] > 0


def test_rejects_empty_bytes() -> None:
    with pytest.raises(ValueError, match="pdf_bytes must not be empty"):
        pdf_to_images(b"")


def test_rejects_corrupted_pdf(documents_dir: Path) -> None:
    with pytest.raises(PDFRenderError):
        pdf_to_images(b"not a real pdf at all")


def test_rejects_zero_page_pdf(documents_dir: Path) -> None:
    pdf_bytes = (documents_dir / "sample.pdf").read_bytes()

    with pytest.raises(PDFRenderError, match="no renderable pages"):
        pdf_to_images(pdf_bytes)
