"""Deterministic lab-report extractor.

This extractor uses regex patterns to parse common lab-report layouts. It is
intended as the default/mock implementation that requires no external models
or credentials. It degrades gracefully when the input is not a lab report.
"""

from __future__ import annotations

import re

from app.models.document import (
    ExtractedLabReport,
    ExtractionResult,
    LabReportMeta,
    LabResult,
    OCRResult,
)
from app.services.normalization import (
    normalise_date,
    normalise_unit,
    parse_numeric_value,
    split_value_and_unit,
)

# Regex for meta fields. Patterns are intentionally permissive to tolerate OCR
# artifacts such as extra spaces or mixed case. English and common Bengali
# labels are both recognised; the structured output remains English.
META_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "patient_name": [
        re.compile(r"(?:patient\s*name|name|patient)[:\-]\s*(.+)", re.IGNORECASE),
        re.compile(r"(?:রোগীর\s*নাম|নাম)[:\-]\s*(.+)", re.IGNORECASE),
    ],
    "age": [
        re.compile(r"age[:\-]\s*(.+?)(?:\s+(?:year|yr|y))?\b", re.IGNORECASE),
        re.compile(r"(?:বয়স|বয়স)[:\-]\s*(.+)", re.IGNORECASE),
    ],
    "sex": [
        re.compile(r"(?:sex|gender)[:\-]\s*(\w+)", re.IGNORECASE),
        re.compile(r"(?:লিঙ্গ|sex)[:\-]\s*(\w+)", re.IGNORECASE),
    ],
    "report_date": [
        re.compile(r"(?:report\s*date|date|reported\s*on)[:\-]\s*(.+)", re.IGNORECASE),
        re.compile(r"(?:তারিখ|date)[:\-]\s*(.+)", re.IGNORECASE),
    ],
    "report_name": [
        re.compile(r"(?:test|report|panel)[ \t]*(?:name)?[ \t]*[:#][ \t]*(.+)", re.IGNORECASE),
    ],
    "lab_name": [
        re.compile(r"(?:lab(?:oratory)?|hospital|clinic)[:\-]\s*(.+)", re.IGNORECASE),
    ],
    "reference_no": [
        re.compile(r"(?:ref(?:erence)?\s*(?:no|number|#)?|reference\s*no)[:\-]\s*(.+)", re.IGNORECASE),
    ],
}


# Regex for a result row. Captures test name, value, optional unit, optional
# reference range, and optional flag.
RESULT_PATTERNS: list[re.Pattern[str]] = [
    # "Hemoglobin: 13.2 g/dL (12.0-16.0) Normal"
    re.compile(
        r"^(?P<test>.+?)[:\-]\s*(?P<value>[^\s(]+(?:\s*[^\s(]+)?)\s*(?P<unit>[^\s(]+)?\s*(?:\((?P<range>[^)]+)\))?\s*(?P<flag>(?:H|L|High|Low|Normal|Abnormal))?$",
        re.IGNORECASE,
    ),
    # "Hemoglobin 13.2 g/dL 12.0-16.0 N"
    re.compile(
        r"^(?P<test>[A-Za-z][A-Za-z0-9\s%./-]+?)\s+(?P<value>[<>]=?\s*[\d\.,]+(?:\s*x\s*10\^-?\d+)?)\s+(?P<unit>[^\s]+)(?:\s+(?P<range>[\d\.,]+\s*[-–—]\s*[\d\.,]+))?(?:\s+(?P<flag>H|L|N|High|Low|Normal))?$",
        re.IGNORECASE,
    ),
]

# Common test names used to improve matching confidence.
COMMON_TEST_NAMES = {
    "hemoglobin",
    "haemoglobin",
    "hb",
    "wbc",
    "white blood cell",
    "rbc",
    "red blood cell",
    "platelet",
    "glucose",
    "cholesterol",
    "triglyceride",
    "creatinine",
    "urea",
    "uric acid",
    "bilirubin",
    "sgpt",
    "sgot",
    "alkaline phosphatase",
    "sodium",
    "potassium",
    "calcium",
    "thyroid stimulating hormone",
    "tsh",
    "hba1c",
    "blood group",
}


def _strip_noise(text: str) -> str:
    """Remove common OCR artifacts from a text fragment."""
    return text.strip(" -\t\n|:")


def _coerce_age(value: str) -> int | float | str:
    """Return a numeric age when the raw value is confidently numeric.

    ``"45"`` -> ``45``, ``"45.5"`` -> ``45.5``. Anything that contains extra
    text (e.g. ``"45 years"`` already stripped) or OCR noise is preserved as a
    string so no information is lost.
    """
    cleaned = value.strip()
    if re.fullmatch(r"\d+", cleaned):
        return int(cleaned)
    if re.fullmatch(r"\d+\.\d+", cleaned):
        return float(cleaned)
    return cleaned


def _extract_meta(raw_text: str) -> tuple[LabReportMeta, set[str]]:
    """Extract header metadata using regex patterns.

    Returns the populated metadata plus a set of raw lines that were consumed
    as metadata so they can be excluded from result-row parsing.
    """
    meta_kwargs: dict[str, int | float | str | None] = {}
    consumed_lines: set[str] = set()
    for field, patterns in META_PATTERNS.items():
        for pattern in patterns:
            match = pattern.search(raw_text)
            if match:
                value = _strip_noise(match.group(1))
                if field == "report_date":
                    value = normalise_date(value)
                extracted_value: int | float | str | None = (
                    _coerce_age(value) if field == "age" else value
                )
                if extracted_value:
                    meta_kwargs[field] = extracted_value
                    # Mark the matching line as consumed if it is a whole line.
                    start = match.start()
                    line_start = raw_text.rfind("\n", 0, start) + 1
                    line_end = raw_text.find("\n", start)
                    if line_end == -1:
                        line_end = len(raw_text)
                    consumed_lines.add(raw_text[line_start:line_end].strip())
                    break
        meta_kwargs.setdefault(field, None)
    return LabReportMeta(**meta_kwargs), consumed_lines


def _extract_results(lines: list[str], consumed_lines: set[str]) -> list[LabResult]:
    """Extract test result rows from OCR lines."""
    results: list[LabResult] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line or len(line) < 3 or line in consumed_lines:
            continue

        for pattern in RESULT_PATTERNS:
            match = pattern.match(line)
            if match:
                test_name = _strip_noise(match.group("test"))
                value_str = _strip_noise(match.group("value"))
                unit = match.group("unit")
                reference_range = match.group("range")
                flag = match.group("flag")

                # Split combined value+unit if the regex kept them together.
                if unit is None:
                    value_str, unit = split_value_and_unit(value_str)

                parsed = parse_numeric_value(value_str)
                if unit:
                    unit = normalise_unit(unit)

                # Only accept rows that look like laboratory results: either a
                # recognised test name or a parseable numeric value.
                looks_like_test = (
                    test_name.lower() in COMMON_TEST_NAMES
                    or parsed.value is not None
                )
                if not looks_like_test:
                    continue

                results.append(
                    LabResult(
                        test_name=test_name,
                        value=parsed.value if parsed.value is not None else value_str,
                        unit=unit,
                        reference_range=_strip_noise(reference_range) if reference_range else None,
                        flag=_strip_noise(flag) if flag else None,
                        raw_line=raw_line,
                    )
                )
                break

    return results


class DeterministicLabReportExtractor:
    """Deterministic regex-based lab-report extractor.

    This implementation requires no external models. It returns an empty but
    valid report when the input is clearly not a lab report, avoiding garbage
    output.
    """

    name: str = "deterministic"

    async def extract(self, ocr_result: OCRResult) -> ExtractionResult:
        """Extract a structured lab report from OCR output."""
        raw_text = ocr_result.raw_text
        lines = [line.text for line in ocr_result.lines] or raw_text.splitlines()

        meta, consumed_lines = _extract_meta(raw_text)
        results = _extract_results(lines, consumed_lines)

        # Graceful degradation: if nothing looks like a lab report, return an
        # empty structured report rather than invented data.
        if not results and not any(
            v is not None for v in meta.model_dump().values()
        ):
            return ExtractionResult(
                raw_text=raw_text,
                report=ExtractedLabReport(),
            )

        return ExtractionResult(
            raw_text=raw_text,
            report=ExtractedLabReport(meta=meta, results=results),
        )
