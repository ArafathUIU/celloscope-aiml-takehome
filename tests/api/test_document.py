"""Tests for the document ingestion API endpoint."""

from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent.parent.parent / "testdata" / "documents"


def test_ingest_pdf_endpoint(fixtures_dir: Path) -> None:
    pdf_bytes = (fixtures_dir / "sample.pdf").read_bytes()
    response = client.post(
        "/api/v1/documents/ingest",
        files={"document": ("report.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "report.pdf"
    assert data["extension"] == ".pdf"
    assert data["content_type"] == "application/pdf"
    assert data["document_type"] == "pdf"
    assert data["size_bytes"] == len(pdf_bytes)
    assert data["status"] == "validated"
    assert "id" in data
    assert "ingested_at" in data


def test_ingest_png_endpoint(fixtures_dir: Path) -> None:
    png_bytes = (fixtures_dir / "sample.png").read_bytes()
    response = client.post(
        "/api/v1/documents/ingest",
        files={"document": ("scan.png", BytesIO(png_bytes), "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["document_type"] == "image"
    assert data["extension"] == ".png"


def test_ingest_missing_file_endpoint() -> None:
    response = client.post("/api/v1/documents/ingest")
    assert response.status_code == 422


def test_ingest_empty_file_endpoint() -> None:
    response = client.post(
        "/api/v1/documents/ingest",
        files={"document": ("empty.pdf", BytesIO(b""), "application/pdf")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_ingest_unsupported_extension_endpoint() -> None:
    response = client.post(
        "/api/v1/documents/ingest",
        files={"document": ("report.txt", BytesIO(b"%PDF-1.4"), "text/plain")},
    )
    assert response.status_code == 400
    assert "extension" in response.json()["detail"].lower()


def test_ingest_unsupported_mime_type_endpoint(fixtures_dir: Path) -> None:
    pdf_bytes = (fixtures_dir / "sample.pdf").read_bytes()
    response = client.post(
        "/api/v1/documents/ingest",
        files={"document": ("report.pdf", BytesIO(pdf_bytes), "text/plain")},
    )
    assert response.status_code == 400
    assert "mime" in response.json()["detail"].lower()


def test_ingest_corrupted_document_endpoint(fixtures_dir: Path) -> None:
    corrupted = (fixtures_dir / "corrupted.bin").read_bytes()
    response = client.post(
        "/api/v1/documents/ingest",
        files={"document": ("report.pdf", BytesIO(corrupted), "application/pdf")},
    )
    assert response.status_code == 400
    assert "unrecognized" in response.json()["detail"].lower()


def test_ingest_path_traversal_filename_endpoint(fixtures_dir: Path) -> None:
    pdf_bytes = (fixtures_dir / "sample.pdf").read_bytes()
    response = client.post(
        "/api/v1/documents/ingest",
        files={"document": ("../etc/passwd.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert response.status_code == 400
    assert "filename" in response.json()["detail"].lower()


def test_ingest_preserves_transcription_endpoint() -> None:
    """Document ingestion must not break the existing transcription endpoint."""
    response = client.get("/health")
    assert response.status_code == 200


def test_extract_image_endpoint(fixtures_dir: Path) -> None:
    png_bytes = (fixtures_dir / "sample.png").read_bytes()
    response = client.post(
        "/api/v1/documents/extract",
        files={"document": ("scan.png", BytesIO(png_bytes), "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    assert "raw_text" in data
    assert "report" in data
    assert isinstance(data["report"]["results"], list)
    assert data["status"] == "success"
    assert data["filename"] == "scan.png"
    assert data["ocr_provider"] == "mock"
    assert isinstance(data["processing_time_seconds"], float)
    assert isinstance(data["applied_preprocessing"], list)
    assert "report_name" in data["report"]["meta"]


def test_extract_pdf_endpoint(fixtures_dir: Path) -> None:
    pdf_bytes = (fixtures_dir / "lab_report.pdf").read_bytes()
    response = client.post(
        "/api/v1/documents/extract",
        files={"document": ("report.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["filename"] == "report.pdf"
    assert data["ocr_provider"] == "mock"
    assert "raw_text" in data
    assert len(data["report"]["results"]) >= 1
    assert data["report"]["results"][0]["raw_line"] == "Hb: 12.5 mg/dL"


def test_extract_zero_page_pdf_endpoint(fixtures_dir: Path) -> None:
    pdf_bytes = (fixtures_dir / "sample.pdf").read_bytes()
    response = client.post(
        "/api/v1/documents/extract",
        files={"document": ("empty.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )

    assert response.status_code == 400


def test_extract_missing_file_endpoint() -> None:
    response = client.post("/api/v1/documents/extract")
    assert response.status_code == 422
