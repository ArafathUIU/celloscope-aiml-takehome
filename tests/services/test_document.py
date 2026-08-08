"""Tests for the document ingestion service."""

from io import BytesIO
from pathlib import Path

import pytest

from app.services.document import DocumentService, DocumentValidationError


@pytest.fixture
def service() -> DocumentService:
    return DocumentService()


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent.parent.parent / "testdata" / "documents"


def test_ingest_valid_pdf(service: DocumentService, fixtures_dir: Path) -> None:
    pdf_bytes = (fixtures_dir / "sample.pdf").read_bytes()
    ingested = service.ingest(BytesIO(pdf_bytes), "report.pdf", "application/pdf")

    assert ingested.original_filename == "report.pdf"
    assert ingested.sanitized_filename == "report.pdf"
    assert ingested.extension == ".pdf"
    assert ingested.content_type == "application/pdf"
    assert ingested.size_bytes == len(pdf_bytes)
    assert ingested.document_type == "pdf"
    assert ingested.temp_path is not None
    assert ingested.temp_path.exists()
    service.cleanup(ingested)
    assert not ingested.temp_path.exists()


def test_ingest_valid_png(service: DocumentService, fixtures_dir: Path) -> None:
    png_bytes = (fixtures_dir / "sample.png").read_bytes()
    ingested = service.ingest(BytesIO(png_bytes), "scan.png", "image/png")

    assert ingested.document_type == "image"
    assert ingested.extension == ".png"
    service.cleanup(ingested)


def test_ingest_valid_jpg(service: DocumentService, fixtures_dir: Path) -> None:
    jpg_bytes = (fixtures_dir / "sample.jpg").read_bytes()
    ingested = service.ingest(BytesIO(jpg_bytes), "photo.jpg", "image/jpeg")

    assert ingested.document_type == "image"
    assert ingested.extension == ".jpg"
    service.cleanup(ingested)


def test_ingest_missing_file(service: DocumentService) -> None:
    with pytest.raises(DocumentValidationError, match="No file provided"):
        service.ingest(None, "report.pdf", "application/pdf")  # type: ignore[arg-type]


def test_ingest_empty_file(service: DocumentService) -> None:
    with pytest.raises(DocumentValidationError, match="Document file is empty"):
        service.ingest(BytesIO(b""), "report.pdf", "application/pdf")


def test_ingest_unsupported_extension(service: DocumentService) -> None:
    with pytest.raises(DocumentValidationError, match="Unsupported file extension"):
        service.ingest(BytesIO(b"%PDF-1.4"), "report.txt", "text/plain")


def test_ingest_unsupported_mime_type(service: DocumentService, fixtures_dir: Path) -> None:
    pdf_bytes = (fixtures_dir / "sample.pdf").read_bytes()
    with pytest.raises(DocumentValidationError, match="Unsupported MIME type"):
        service.ingest(BytesIO(pdf_bytes), "report.pdf", "text/plain")


def test_ingest_corrupted_document(service: DocumentService, fixtures_dir: Path) -> None:
    corrupted = (fixtures_dir / "corrupted.bin").read_bytes()
    with pytest.raises(DocumentValidationError, match="Unrecognized document format"):
        service.ingest(BytesIO(corrupted), "report.pdf", "application/pdf")


def test_ingest_filename_content_mismatch(service: DocumentService, fixtures_dir: Path) -> None:
    png_bytes = (fixtures_dir / "sample.png").read_bytes()
    with pytest.raises(DocumentValidationError, match="Filename extension does not match"):
        service.ingest(BytesIO(png_bytes), "report.pdf", "image/png")


def test_ingest_path_traversal_filename(service: DocumentService, fixtures_dir: Path) -> None:
    pdf_bytes = (fixtures_dir / "sample.pdf").read_bytes()
    with pytest.raises(DocumentValidationError, match="Invalid filename"):
        service.ingest(BytesIO(pdf_bytes), "../etc/passwd.pdf", "application/pdf")


def test_ingest_absolute_path_filename(service: DocumentService, fixtures_dir: Path) -> None:
    pdf_bytes = (fixtures_dir / "sample.pdf").read_bytes()
    with pytest.raises(DocumentValidationError, match="Invalid filename"):
        service.ingest(BytesIO(pdf_bytes), "C:/Windows/system32.pdf", "application/pdf")


def test_ingest_cleans_unusual_characters(service: DocumentService, fixtures_dir: Path) -> None:
    pdf_bytes = (fixtures_dir / "sample.pdf").read_bytes()
    ingested = service.ingest(BytesIO(pdf_bytes), "report<bad>.pdf", "application/pdf")

    assert "<" not in ingested.sanitized_filename
    assert ">" not in ingested.sanitized_filename
    assert ingested.sanitized_filename == "report_bad_.pdf"
    service.cleanup(ingested)


def test_ingest_file_size_limit(service: DocumentService) -> None:
    oversized = b"%PDF-1.4\n" + b"x" * (26 * 1024 * 1024)
    with pytest.raises(DocumentValidationError, match="Document exceeds"):
        service.ingest(BytesIO(oversized), "big.pdf", "application/pdf")
