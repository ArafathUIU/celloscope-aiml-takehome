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
    assert result.report.meta.age == 45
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


@pytest.mark.anyio
async def test_extracts_report_name(extractor: DeterministicLabReportExtractor) -> None:
    raw_text = (
        "Patient Report\n"
        "Test: Complete Blood Count\n"
        "Haemoglobin: 13.5 g/dL\n"
        "RBC Count: 4.5 million/uL\n"
    )
    ocr = OCRResult(
        raw_text=raw_text,
        lines=[OCRLine(text=line) for line in raw_text.splitlines()],
        provider="mock",
    )

    result = await extractor.extract(ocr)

    assert result.report.meta.report_name == "Complete Blood Count"
    assert result.report.meta.patient_name is None
    assert len(result.report.results) == 2


@pytest.mark.anyio
async def test_age_numeric_when_clean_and_string_when_noisy(
    extractor: DeterministicLabReportExtractor,
) -> None:
    clean = OCRResult(
        raw_text="Age: 45",
        lines=[OCRLine(text="Age: 45")],
        provider="mock",
    )
    result_clean = await extractor.extract(clean)
    assert result_clean.report.meta.age == 45

    noisy = OCRResult(
        raw_text="Age: unknown",
        lines=[OCRLine(text="Age: unknown")],
        provider="mock",
    )
    result_noisy = await extractor.extract(noisy)
    assert result_noisy.report.meta.age == "unknown"


@pytest.mark.anyio
async def test_malformed_ocr_text_does_not_crash(
    extractor: DeterministicLabReportExtractor,
) -> None:
    raw_text = "##$$@@ [[{{ \nName: ::: \nAge: ??? \nHb: ::: \n----"
    ocr = OCRResult(
        raw_text=raw_text,
        lines=[OCRLine(text=line) for line in raw_text.splitlines()],
        provider="mock",
    )

    result = await extractor.extract(ocr)

    assert result.raw_text == raw_text
    assert isinstance(result.report.results, list)


@pytest.mark.anyio
async def test_empty_ocr_result(extractor: DeterministicLabReportExtractor) -> None:
    ocr = OCRResult(raw_text="", lines=[], provider="mock")

    result = await extractor.extract(ocr)

    assert result.raw_text == ""
    assert result.report.results == []
    assert all(v is None for v in result.report.meta.model_dump().values())


@pytest.mark.anyio
async def test_clean_fixture_text_extracts_full_report(
    extractor: DeterministicLabReportExtractor,
) -> None:
    raw_text = (
        "Patient Report\n"
        "Name: Test Patient\n"
        "Age: 45 Sex: Male\n"
        "Test: Complete Blood Count\n"
        "Haemoglobin: 13.5 g/dL\n"
        "RBC Count: 4.5 million/uL\n"
    )
    ocr = OCRResult(
        raw_text=raw_text,
        lines=[OCRLine(text=line) for line in raw_text.splitlines()],
        provider="mock",
    )

    result = await extractor.extract(ocr)

    meta = result.report.meta
    assert meta.patient_name == "Test Patient"
    assert meta.age == 45
    assert meta.sex == "Male"
    assert meta.report_name == "Complete Blood Count"

    assert len(result.report.results) == 2
    haemoglobin = result.report.results[0]
    assert haemoglobin.test_name == "Haemoglobin"
    assert haemoglobin.value == pytest.approx(13.5)
    assert haemoglobin.unit == "g/dL"

    rbc = result.report.results[1]
    assert rbc.test_name == "RBC Count"
    assert rbc.value == pytest.approx(4.5)
    assert rbc.unit == "million/uL"
