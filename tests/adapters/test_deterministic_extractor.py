"""Tests for the deterministic lab-report extractor."""

import pytest

from app.adapters.extraction.base import LabReportExtractor
from app.adapters.extraction.deterministic import DeterministicLabReportExtractor
from app.models.document import OCRLine, OCRResult


@pytest.fixture
def extractor() -> DeterministicLabReportExtractor:
    return DeterministicLabReportExtractor()


def test_satisfies_protocol(extractor: DeterministicLabReportExtractor) -> None:
    assert isinstance(extractor, LabReportExtractor)


@pytest.mark.anyio
async def test_extracts_meta_and_results(extractor: DeterministicLabReportExtractor) -> None:
    raw_text = (
        "Patient Name: Md. Rahim\n"
        "Age: 45\n"
        "Sex: Male\n"
        "Date: 15-01-2024\n"
        "Lab: City Lab\n"
        "Ref: LAB-12345\n"
        "Hemoglobin: 13.2 g/dL (12.0-16.0) Normal\n"
    )
    ocr = OCRResult(
        raw_text=raw_text,
        lines=[OCRLine(text=line) for line in raw_text.splitlines()],
        provider="mock",
    )

    result = await extractor.extract(ocr)

    assert result.raw_text == raw_text
    assert result.report.meta.patient_name == "Md. Rahim"
    assert result.report.meta.age == "45"
    assert result.report.meta.sex == "Male"
    assert result.report.meta.report_date == "2024-01-15"
    assert result.report.meta.lab_name == "City Lab"
    assert result.report.meta.reference_no == "LAB-12345"

    assert len(result.report.results) == 1
    hemoglobin = result.report.results[0]
    assert hemoglobin.test_name == "Hemoglobin"
    assert hemoglobin.value == pytest.approx(13.2)
    assert hemoglobin.unit == "g/dL"
    assert hemoglobin.reference_range == "12.0-16.0"
    assert hemoglobin.flag == "Normal"
    assert hemoglobin.raw_line == "Hemoglobin: 13.2 g/dL (12.0-16.0) Normal"


@pytest.mark.anyio
async def test_preserves_bengali_raw_text(extractor: DeterministicLabReportExtractor) -> None:
    raw_text = "রোগীর নাম: Md. Rahim\nHemoglobin: 13.2 g/dL"
    ocr = OCRResult(
        raw_text=raw_text,
        lines=[OCRLine(text=line) for line in raw_text.splitlines()],
        provider="mock",
    )

    result = await extractor.extract(ocr)

    assert result.raw_text == raw_text
    assert "রোগীর নাম" in result.raw_text
    assert result.report.meta.patient_name == "Md. Rahim"
    assert len(result.report.results) == 1


@pytest.mark.anyio
async def test_extracts_abnormal_flags(extractor: DeterministicLabReportExtractor) -> None:
    raw_text = "Glucose: 95 mg/dL (70-100) H"
    ocr = OCRResult(
        raw_text=raw_text,
        lines=[OCRLine(text=raw_text)],
        provider="mock",
    )

    result = await extractor.extract(ocr)

    assert result.report.results[0].flag == "H"


@pytest.mark.anyio
async def test_handles_missing_fields_without_hallucination(
    extractor: DeterministicLabReportExtractor,
) -> None:
    raw_text = "Hemoglobin: 13.2 g/dL"
    ocr = OCRResult(
        raw_text=raw_text,
        lines=[OCRLine(text=raw_text)],
        provider="mock",
    )

    result = await extractor.extract(ocr)

    assert result.report.meta.patient_name is None
    assert result.report.meta.age is None
    assert result.report.results[0].test_name == "Hemoglobin"


@pytest.mark.anyio
async def test_graceful_degradation_for_non_lab_report(
    extractor: DeterministicLabReportExtractor,
) -> None:
    raw_text = "This is a random note with no medical data."
    ocr = OCRResult(
        raw_text=raw_text,
        lines=[OCRLine(text=raw_text)],
        provider="mock",
    )

    result = await extractor.extract(ocr)

    assert result.raw_text == raw_text
    assert result.report.results == []
    assert all(v is None for v in result.report.meta.model_dump().values())


@pytest.mark.anyio
async def test_extracts_multiple_tests(extractor: DeterministicLabReportExtractor) -> None:
    raw_text = (
        "Hb: 12.5 mg/dL\n"
        "WBC: 7,500 /µL\n"
        "Glucose: 95 mg/dL"
    )
    ocr = OCRResult(
        raw_text=raw_text,
        lines=[OCRLine(text=line) for line in raw_text.splitlines()],
        provider="mock",
    )

    result = await extractor.extract(ocr)

    assert len(result.report.results) == 3
    assert result.report.results[0].test_name == "Hb"
    assert result.report.results[1].value == pytest.approx(7500.0)
    assert result.report.results[2].unit == "mg/dL"
