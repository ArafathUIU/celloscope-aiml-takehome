"""Full document-pipeline tests (Phase 3.5).

These tests exercise the complete chain:

    document -> ingestion -> preprocessing -> OCR -> extraction -> structured report

The mock pipeline is fully deterministic and runs without models. The real
PaddleOCR pipeline is marked ``integration`` and skips when PaddleOCR is not
installed.
"""

from pathlib import Path

import pytest

from app.adapters.extraction.deterministic import DeterministicLabReportExtractor
from app.adapters.ocr.mock import MockOCRProvider
from app.models.document import ExtractionResult
from app.services.document import DocumentService
from app.services.extraction import ExtractionService

CLEAN_OCR_LINES = [
    "Patient Report",
    "Name: Test Patient",
    "Age: 45 Sex: Male",
    "Test: Complete Blood Count",
    "Haemoglobin: 13.5 g/dL",
    "RBC Count: 4.5 million/uL",
]


@pytest.fixture
def clean_image_bytes() -> bytes:
    path = (
        Path(__file__).parent.parent.parent
        / "testdata"
        / "preprocessing"
        / "clean.png"
    )
    return path.read_bytes()


@pytest.fixture
def lab_report_pdf_bytes() -> bytes:
    path = (
        Path(__file__).parent.parent.parent
        / "testdata"
        / "documents"
        / "lab_report.pdf"
    )
    return path.read_bytes()


@pytest.fixture
def real_lab_report_bytes() -> bytes:
    path = (
        Path(__file__).parent.parent.parent
        / "testdata"
        / "documents"
        / "real_lab_report.png"
    )
    return path.read_bytes()


def _mock_service(preprocess: bool = False) -> ExtractionService:
    return ExtractionService(
        ocr_provider=MockOCRProvider(raw_lines=CLEAN_OCR_LINES),
        extractor=DeterministicLabReportExtractor(),
        preprocess=preprocess,
    )


def _assert_clean_report(result: ExtractionResult) -> None:
    meta = result.report.meta
    assert meta.patient_name == "Test Patient"
    assert meta.age == 45
    assert meta.sex == "Male"
    assert meta.report_name == "Complete Blood Count"

    assert len(result.report.results) == 2
    haemoglobin, rbc = result.report.results
    assert haemoglobin.test_name == "Haemoglobin"
    assert haemoglobin.value == pytest.approx(13.5)
    assert haemoglobin.unit == "g/dL"
    assert rbc.test_name == "RBC Count"
    assert rbc.value == pytest.approx(4.5)
    assert rbc.unit == "million/uL"


@pytest.mark.anyio
async def test_mock_pipeline_produces_structured_report() -> None:
    result = await _mock_service().extract(b"fake-image-bytes")

    _assert_clean_report(result)
    assert "Complete Blood Count" in result.raw_text


@pytest.mark.anyio
async def test_mock_pipeline_with_preprocessing(clean_image_bytes: bytes) -> None:
    service = _mock_service(preprocess=True)
    result = await service.extract(clean_image_bytes)

    assert service.preprocessing_operations == ["deskew", "adaptive_threshold"]
    _assert_clean_report(result)


@pytest.mark.anyio
async def test_mock_pipeline_through_ingestion(clean_image_bytes: bytes) -> None:
    """Ingestion -> bytes -> service, mirroring the API endpoint."""
    from io import BytesIO

    document_service = DocumentService()
    ingested = document_service.ingest(
        BytesIO(clean_image_bytes),
        filename="clean.png",
        content_type="image/png",
    )
    try:
        image_bytes = ingested.temp_path.read_bytes() if ingested.temp_path else b""
        assert image_bytes
        result = await _mock_service().extract(image_bytes)
        _assert_clean_report(result)
    finally:
        document_service.cleanup(ingested)


@pytest.mark.anyio
async def test_empty_ocr_pipeline_returns_empty_report() -> None:
    service = ExtractionService(
        ocr_provider=MockOCRProvider(raw_lines=[]),
        extractor=DeterministicLabReportExtractor(),
    )
    result = await service.extract(b"fake-image-bytes")

    assert result.report.results == []
    assert all(v is None for v in result.report.meta.model_dump().values())


@pytest.mark.anyio
async def test_mock_pipeline_pdf(lab_report_pdf_bytes: bytes) -> None:
    service = _mock_service()
    result = await service.extract_pdf(lab_report_pdf_bytes)

    _assert_clean_report(result)
    assert "Complete Blood Count" in result.raw_text


@pytest.mark.integration
@pytest.mark.anyio
async def test_real_paddleocr_pipeline_pdf(lab_report_pdf_bytes: bytes) -> None:
    """Real pipeline over a PDF: render -> PaddleOCR -> extractor."""
    paddleocr = pytest.importorskip("paddleocr")
    _ = paddleocr

    from app.adapters.ocr.paddle_ocr import PaddleOCRProvider

    service = ExtractionService(
        ocr_provider=PaddleOCRProvider(show_log=False),
        extractor=DeterministicLabReportExtractor(),
    )

    result = await service.extract_pdf(lab_report_pdf_bytes)

    assert "13.5" in result.raw_text
    assert "g/dL" in result.raw_text
    assert result.report.meta.patient_name == "Test Patient"
    assert result.report.meta.age == 45
    assert result.report.meta.report_name == "Complete Blood Count"
    assert len(result.report.results) == 2


@pytest.mark.integration
@pytest.mark.anyio
async def test_real_paddleocr_pipeline(clean_image_bytes: bytes) -> None:
    """Real pipeline: PaddleOCR -> extractor -> structured report.

    Skipped gracefully when PaddleOCR is not installed. On the clean.png
    fixture the raw OCR text is exact, so the structured result must match.
    """
    paddleocr = pytest.importorskip("paddleocr")
    _ = paddleocr

    from app.adapters.ocr.paddle_ocr import PaddleOCRProvider

    service = ExtractionService(
        ocr_provider=PaddleOCRProvider(show_log=False),
        extractor=DeterministicLabReportExtractor(),
    )

    result = await service.extract(clean_image_bytes)

    assert "13.5" in result.raw_text
    assert "g/dL" in result.raw_text
    assert "4.5" in result.raw_text
    assert result.report.meta.patient_name == "Test Patient"
    assert result.report.meta.age == 45
    assert result.report.meta.sex == "Male"
    assert result.report.meta.report_name == "Complete Blood Count"
    assert len(result.report.results) == 2


@pytest.mark.integration
@pytest.mark.anyio
async def test_real_paddleocr_pipeline_with_preprocessing(clean_image_bytes: bytes) -> None:
    """Real pipeline including the deterministic preprocessing stage."""
    paddleocr = pytest.importorskip("paddleocr")
    _ = paddleocr

    from app.adapters.ocr.paddle_ocr import PaddleOCRProvider

    service = ExtractionService(
        ocr_provider=PaddleOCRProvider(show_log=False),
        extractor=DeterministicLabReportExtractor(),
        preprocess=True,
    )

    result = await service.extract(clean_image_bytes)

    assert result.report.meta.patient_name == "Test Patient"
    assert result.report.meta.age == 45
    assert len(result.report.results) == 2


# Real-world lab-report fixture: F.H. Lab haematology + blood glucose report.
# OCR (PaddleOCR 3.x) reads this image very accurately; the assertions below
# verify that the important content is actually detected in the raw OCR text.
REAL_LAB_REPORT_OCR_MARKERS = [
    "MRS FOUZIA YASMIN",
    "Age / Sex",
    "32 Year(s)/Female",
    "Hemoglobin(HB)",
    "Total RBCs",
    "HCT",
    "MCV",
    "MCH",
    "MCHC",
    "Platelet Count",
    "WBC (TLC)",
    "Neutrophils",
    "Lymphocytes",
    "Monocytes",
    "Eosinophils",
    "Sugar Random",
]

# Expected structured extraction for the clinically important rows of the real
# fixture: test name -> (value, unit, reference range). The test name is
# matched case-insensitively; units/ranges that OCR reads inconsistently (e.g.
# the RBC unit cell) are omitted so the test checks stable clinical fields.
REAL_LAB_REPORT_EXPECTED: dict[str, tuple[float, str | None, str]] = {
    "hemoglobin(hb)": (11.3, "g/dL", "11.50-16.00"),
    "total rbcs": (3.98, None, "4.00-6.00"),
    "hct": (31.0, "%", "36.00-46.00"),
    "mcv": (78.0, None, "73.00-93.00"),
    "mch": (28.4, "pg", "27.00- 32.00"),
    "mchc": (36.4, "g/dL", "31.00-35.00"),
    "platelet count": (406.0, None, "150.00-400.00"),
    "wbc (tlc)": (11.4, None, "4.00-11.00"),
    "neutrophils": (63.0, "%", "40.00-75.00"),
    "lymphocytes": (30.0, "%", "20.00-50.00"),
    "monocytes": (5.0, "%", "2.00- 10.00"),
    "eosinophils": (2.0, "%", "1.00-6.00"),
    "sugar random": (74.0, "mg/dL", "70.00-160.00"),
}


@pytest.mark.integration
@pytest.mark.anyio
async def test_real_paddleocr_extracts_real_lab_report_structured(
    real_lab_report_bytes: bytes,
) -> None:
    """Real pipeline on the real lab report: document -> PaddleOCR -> extractor.

    Skipped gracefully when PaddleOCR is not installed. Runs the pipeline the
    same way the app is actually configured (``build_extraction_service`` with
    ``OCR_PROVIDER=paddleocr``): PaddleOCR 3.x applies its own document
    preprocessing, so the deterministic deskew/adaptive-threshold stage is off
    by default. Enabling it degrades OCR on this photographed report, so the
    test intentionally matches the production configuration.

    Verifies the structured report contains every clinically important row of
    the haematology and blood-glucose panels, with the correct value, unit,
    and reference range.
    """
    paddleocr = pytest.importorskip("paddleocr")
    _ = paddleocr

    from app.adapters.ocr.paddle_ocr import PaddleOCRProvider

    service = ExtractionService(
        ocr_provider=PaddleOCRProvider(show_log=False),
        extractor=DeterministicLabReportExtractor(),
        preprocess=False,
    )

    result = await service.extract(real_lab_report_bytes)

    assert isinstance(result.raw_text, str)
    assert result.raw_text, "PaddleOCR returned no text for the real lab report"

    missing = [marker for marker in REAL_LAB_REPORT_OCR_MARKERS if marker not in result.raw_text]
    assert not missing, f"PaddleOCR missed expected content: {missing}"

    assert result.report.meta.patient_name == "MRS FOUZIA YASMIN"
    assert result.report.meta.age == 32
    assert result.report.meta.sex == "Female"
    assert result.report.meta.reference_no == "30-102018-32464"
    assert result.report.meta.report_name == "HEMATOLOGY REPORT"

    by_name = {(res.test_name or "").lower(): res for res in result.report.results}
    assert len(by_name) == len(result.report.results), "duplicate test names extracted"

    missing_tests = [name for name in REAL_LAB_REPORT_EXPECTED if name not in by_name]
    assert not missing_tests, f"missing structured results: {missing_tests}"

    for name, (expected_value, expected_unit, expected_range) in REAL_LAB_REPORT_EXPECTED.items():
        res = by_name[name]
        assert res.value == pytest.approx(expected_value, rel=0.05), name
        if expected_unit is not None:
            assert res.unit == expected_unit, name
        assert res.reference_range == expected_range, name
