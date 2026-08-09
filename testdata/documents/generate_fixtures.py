"""Generate minimal deterministic document fixtures for Phase 3.1 tests.

Run with:

    uv run python testdata/documents/generate_fixtures.py

This script produces:
- sample.pdf: a minimal syntactically valid PDF.
- sample.png: a 1x1 transparent PNG.
- sample.jpg: a minimal valid JPEG.
- corrupted.bin: random bytes for negative validation tests.
"""

import struct
import zlib
from pathlib import Path

FIXTURES_DIR = Path(__file__).parent


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    chunk = chunk_type + data
    crc = zlib.crc32(chunk) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk + struct.pack(">I", crc)


def generate_png() -> bytes:
    """Generate a minimal 1x1 transparent PNG."""
    width, height = 1, 1
    raw = b"\x00\x00\x00\x00"  # one RGBA pixel, filter byte + rgba
    compressed = zlib.compress(raw)

    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat_data = compressed

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = _png_chunk(b"IHDR", ihdr_data)
    idat = _png_chunk(b"IDAT", idat_data)
    iend = _png_chunk(b"IEND", b"")
    return signature + ihdr + idat + iend


def generate_jpg() -> bytes:
    """Generate a JPEG-shaped byte sequence with valid magic bytes.

    Phase 3.1 only validates ingestion (magic bytes + extension + MIME).
    A fully decoded JPEG is not required because OCR is not implemented yet.
    """
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + b"\x00" * 64


def generate_pdf() -> bytes:
    """Generate a minimal syntactically valid PDF."""
    return (
        b"%PDF-1.4\n"
        b"1 0 obj\n"
        b"<< /Type /Catalog /Pages 2 0 R >>\n"
        b"endobj\n"
        b"2 0 obj\n"
        b"<< /Type /Pages /Kids [] /Count 0 >>\n"
        b"endobj\n"
        b"xref\n"
        b"0 3\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000078 00000 n \n"
        b"trailer\n"
        b"<< /Size 3 /Root 1 0 R >>\n"
        b"startxref\n"
        b"146\n"
        b"%%EOF\n"
    )


LAB_REPORT_LINES = [
    "Patient Report",
    "Name: Test Patient",
    "Age: 45 Sex: Male",
    "Test: Complete Blood Count",
    "Haemoglobin: 13.5 g/dL",
    "RBC Count: 4.5 million/uL",
]


def generate_lab_report_pdf() -> bytes:
    """Generate a single-page PDF containing the controlled lab-report text.

    Rendered with PyMuPDF so it can be used for real PDF OCR integration
    testing. The text matches the ``clean.png`` preprocessing fixture.
    """
    import pymupdf

    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    y = 72
    for line in LAB_REPORT_LINES:
        page.insert_text((72, y), line, fontsize=14, fontname="helv")
        y += 26
    return document.tobytes()


def main() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

    (FIXTURES_DIR / "sample.pdf").write_bytes(generate_pdf())
    (FIXTURES_DIR / "sample.png").write_bytes(generate_png())
    (FIXTURES_DIR / "sample.jpg").write_bytes(generate_jpg())
    (FIXTURES_DIR / "lab_report.pdf").write_bytes(generate_lab_report_pdf())
    (FIXTURES_DIR / "corrupted.bin").write_bytes(b"\x00\x01\x02NOT_A_VALID_FILE")

    print(f"Fixtures written to {FIXTURES_DIR.resolve()}")
    for path in sorted(FIXTURES_DIR.iterdir()):
        if path.is_file():
            print(f"  {path.name}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
