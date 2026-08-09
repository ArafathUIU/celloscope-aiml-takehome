"""Deterministic lab-report extractor.

This extractor uses regex patterns and, when available, OCR bounding-box
geometry to parse common lab-report layouts. It is intended as the default
implementation that requires no external models or credentials, and it degrades
gracefully when the input is not a lab report.

Two parsing strategies are combined:

1. **Inline rows** — ``"Hemoglobin: 13.2 g/dL (12.0-16.0) Normal"``. Used for
   simple one-line-per-test reports, and as the fallback when the OCR provider
   supplies no bounding boxes.
2. **Table rows** — when the OCR provider supplies per-line bounding boxes the
   lines are re-clustered into visual table rows (vertical overlap) and sorted
   left-to-right, then each row's tokens are classified into test name, value,
   unit, and reference range. This is robust to OCR line ordering: a table cell
   column order does not need to match a hard-coded sequence.

The extractor is intentionally deterministic: it uses known lab-field
patterns, numeric parsing, unit/reference-range recognition, metadata labels,
and contextual neighbouring lines rather than a model. Anything that cannot be
confidently classified is ignored rather than guessed, so reference ranges,
dates, and identifiers are never reported as laboratory results.
"""

from __future__ import annotations

import re

from app.models.document import (
    ExtractedLabReport,
    ExtractionResult,
    LabReportMeta,
    LabResult,
    OCRLine,
    OCRResult,
)
from app.services.normalization import (
    normalise_date,
    normalise_unit,
    parse_numeric_value,
    split_value_and_unit,
)

# Regex for a result row in the inline "test: value unit (range) flag" format.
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

# ---------------------------------------------------------------------------
# Metadata label extraction
# ---------------------------------------------------------------------------

# Ordered label patterns. Order matters: more specific labels (e.g. "Patient
# Name:") are matched before generic ones (e.g. "Name:"). Each entry maps to
# (field, value). Bengali labels are recognised too; the structured output
# remains English.
_META_LABEL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("age_sex", re.compile(r"^\s*age\s*[/|\\]\s*sex\s*[:\-]?\s*(.*)$", re.IGNORECASE)),
    ("age_sex", re.compile(r"^\s*sex\s*[/|\\]\s*age\s*[:\-]?\s*(.*)$", re.IGNORECASE)),
    ("patient_name", re.compile(r"^\s*patient\s*name\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("patient_name", re.compile(r"^\s*patient\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("patient_name", re.compile(r"^\s*(?:রোগীর\s*নাম|নাম)\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("patient_name", re.compile(r"^\s*name\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("lab_number", re.compile(r"^\s*lab(?:oratory)?\s*number\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("reference_no", re.compile(r"^\s*ref(?:erence)?\s*(?:no\.?|number|#)?\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("report_date", re.compile(r"^\s*(?:report(?:ed)?\s*date|reported\s*on|date\s*of\s*(?:report|issue))\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("report_date", re.compile(r"^\s*date\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("report_date", re.compile(r"^\s*তারিখ\s*[:\-]\s*(.+)$")),
    ("age", re.compile(r"^\s*age\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("age", re.compile(r"^\s*(?:বয়স|বয়স)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("sex", re.compile(r"^\s*(?:sex|gender)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("sex", re.compile(r"^\s*লিঙ্গ\s*[:\-]\s*(.+)$")),
    ("report_name", re.compile(r"^\s*(?:test|report|panel)\s*(?:name)?\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("lab_name", re.compile(r"^\s*(?:lab(?:oratory)?|hospital|clinic)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
]

# Section headers such as "HEMATOLOGY REPORT" / "BLOOD GLUCOSE REPORT".
_SECTION_HEADER_RE = re.compile(
    r"^(?:[A-Za-z][A-Za-z &()/\-.]*?)\s+REPORT$", re.IGNORECASE
)
# Generic titles that are not informative report/panel names.
_GENERIC_TITLE_RE = re.compile(r"^(?:patient|medical|lab(?:oratory)?)\b", re.IGNORECASE)


def _strip_noise(text: str) -> str:
    """Remove common OCR artifacts from a text fragment."""
    return text.strip(" -\t\n|:")


def _coerce_age(value: str) -> int | float | str:
    """Return a numeric age when the raw value is confidently numeric.

    ``"45"`` -> ``45``, ``"45.5"`` -> ``45.5``. Anything that contains extra
    text (e.g. ``"45 years"``) or OCR noise is preserved as a string so no
    information is lost.
    """
    cleaned = value.strip()
    if re.fullmatch(r"\d+", cleaned):
        return int(cleaned)
    if re.fullmatch(r"\d+\.\d+", cleaned):
        return float(cleaned)
    return cleaned


def _normalise_sex(raw: str) -> str:
    """Map common sex tokens to a canonical English label."""
    low = raw.strip().lower()
    if low in {"m", "male", "boy"}:
        return "Male"
    if low in {"f", "female", "girl"}:
        return "Female"
    return raw.strip().capitalize()


def _parse_age(value: str) -> tuple[int | float | str, str | None]:
    """Parse an age value, optionally combined with sex on the same line.

    Handles ``"45"``, ``"45 Sex: Male"``, ``"45 Male"``. Returns ``(age, sex)``
    where ``sex`` is ``None`` when absent.
    """
    combined = re.match(
        r"^\s*(?P<age>\d+(?:\.\d+)?)\s*(?:sex|gender)\s*[:\-]?\s*(?P<sex>[A-Za-z]+)\s*$",
        value,
        re.IGNORECASE,
    )
    if combined:
        return _coerce_age(combined.group("age")), _normalise_sex(combined.group("sex"))
    if re.fullmatch(r"\s*\d+(?:\.\d+)?\s*", value):
        return _coerce_age(value.strip()), None
    return value.strip(), None


def _parse_age_sex(value: str) -> tuple[int | float | str, str] | None:
    """Parse combined age/sex values such as ``"32 Year(s)/Female"``."""
    match = re.match(
        r"^\s*(?P<age>\d+(?:\.\d+)?)"
        r"\s*(?:year\s*\(\s*s\s*\)|years|year|yrs|yr|y)?\s*[/|]\s*"
        r"(?P<sex>[A-Za-z]+)\s*$",
        value,
        re.IGNORECASE,
    )
    if not match:
        return None
    return _coerce_age(match.group("age")), _normalise_sex(match.group("sex"))


def _is_section_header(text: str) -> bool:
    """True for lines like ``"HEMATOLOGY REPORT"``, ignoring generic titles."""
    if not _SECTION_HEADER_RE.match(text):
        return False
    return not _GENERIC_TITLE_RE.match(text)


def _extract_meta(lines: list[str]) -> tuple[LabReportMeta, set[str]]:
    """Extract header metadata using label patterns and following-line values.

    Returns the populated metadata plus the set of raw lines consumed as
    metadata so they can be excluded from result-row parsing.
    """
    meta = LabReportMeta()
    consumed: set[str] = set()

    def next_value(index: int, label_line: str) -> tuple[str | None, set[str]]:
        """Return the value on the line following a bare ``Label:`` line."""
        value: str | None = None
        extra_consumed: set[str] = set()
        j = index + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines):
            candidate = lines[j].strip()
            # Do not treat another label as this label's value.
            if not any(p.match(candidate) for _, p in _META_LABEL_PATTERNS):
                value = candidate
                extra_consumed.add(candidate)
        return value, extra_consumed

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped in consumed:
            continue

        label_match: tuple[str, str] | None = None
        for field, pattern in _META_LABEL_PATTERNS:
            match = pattern.match(stripped)
            if match:
                label_match = (field, match.group(1).strip())
                break
        if label_match is None:
            continue

        field, value = label_match
        consumed.add(stripped)

        if not value:
            next_val, extra = next_value(i, stripped)
            consumed.update(extra)
            value = next_val or ""
        if not value:
            continue

        if field == "age_sex":
            parsed = _parse_age_sex(value)
            if parsed:
                meta.age, meta.sex = parsed
        elif field == "age":
            age, sex = _parse_age(value)
            meta.age = age
            if sex is not None and meta.sex is None:
                meta.sex = sex
        elif field == "sex":
            if meta.sex is None:
                meta.sex = _normalise_sex(value)
        elif field == "patient_name":
            if meta.patient_name is None:
                meta.patient_name = _strip_noise(value)
        elif field == "report_date":
            if meta.report_date is None:
                meta.report_date = normalise_date(value)
        elif field == "report_name":
            if meta.report_name is None:
                meta.report_name = _strip_noise(value)
        elif field == "lab_name":
            if meta.lab_name is None:
                meta.lab_name = _strip_noise(value)
        elif field in {"reference_no", "lab_number"}:
            if meta.reference_no is None:
                meta.reference_no = _strip_noise(value)

    # Report name fallback: the first report section header. When a report
    # contains several sections only the first is kept; the schema has a single
    # report_name field.
    if meta.report_name is None:
        for line in lines:
            candidate = line.strip()
            if candidate and candidate not in consumed and _is_section_header(candidate):
                meta.report_name = candidate
                consumed.add(candidate)
                break

    return meta, consumed


# ---------------------------------------------------------------------------
# Result-row extraction
# ---------------------------------------------------------------------------

_RANGE_RE = re.compile(r"^\s*\d+(?:\.\d+)?\s*[-–—]\s*\d+(?:\.\d+)?\s*$")
_NUMBER_RE = re.compile(r"^\s*\d+(?:[.,]\d+)?\s*$")
_COMPARATOR_NUMBER_RE = re.compile(r"^\s*[<>]=?\s*\d+(?:[.,]\d+)?\s*$")
_IDENTIFIER_RE = re.compile(
    r"^\s*(?:\d{2,}-\d{4,6}-\d{3,5}|\d+--\d+|OPD-\d+|NO-\d+)\s*$",
    re.IGNORECASE,
)
_DATE_TIME_RE = re.compile(
    r"\b\d{1,2}[-/ ](?:[A-Za-z]{3,9})[-/ ]\d{2,4}\b"
    r"|\b\d{1,2}:\d{2}\s*[ap]m\b",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"^\s*(?:g/dl|gm/dl|mg/dl|mmol/l|umol/l|µmol/l|mcmol/l|mcg/dl|ng/dl|pg/ml|"
    r"u/l|iu/l|iu/ml|mcg/ml|pg|ng|ug|mcg|mg|g|kg|ml|dl|cl|l|fl|fL|%|u|m|mmol|"
    r"mcmol|/ul|/µl|/uL|/ml|/dl|/l|cells/ul|cells/uL|million/ul|million/uL|"
    r"x10\^?\d+(?:[a-z]|\^)?|10\^3/ul|10\^3/uL|10\^6/ul|10\^6/uL|10\^9/l|10\^12/l)\s*$",
    re.IGNORECASE,
)
_TABLE_HEADERS = {
    "test",
    "result",
    "unit",
    "reference range",
    "ref range",
    "normal range",
    "biological reference",
    "biological reference range",
    "observed value",
    "value",
    "parameter",
    "parameters",
    "sample",
    "sl",
    "si",
    "si no",
    "sr",
    "serial",
}

# Recognised laboratory test names. Used to accept inline rows whose value is a
# non-numeric qualitative result (e.g. ``Blood Group: B+``) while still
# rejecting lines like ``Tel: 042-37498557`` that merely look like ``test:``.
_KNOWN_TEST_NAMES = {
    "hb",
    "haemoglobin",
    "hemoglobin",
    "rbc",
    "wbc",
    "hct",
    "mcv",
    "mch",
    "mchc",
    "platelet",
    "platelets",
    "platelet count",
    "glucose",
    "sugar",
    "sugar random",
    "hba1c",
    "cholesterol",
    "triglyceride",
    "hdl",
    "ldl",
    "creatinine",
    "urea",
    "bilirubin",
    "tsh",
    "t3",
    "t4",
    "esr",
    "crp",
    "blood group",
    "blood",
    "urine",
    "urine analysis",
    "hiv",
    "hbsag",
    "hcv",
    "anti hcv",
    "pregnancy",
    "pregnancy test",
}


def _is_unit(text: str) -> bool:
    """True when the token is a recognised laboratory unit."""
    return _UNIT_RE.fullmatch(text.strip()) is not None


def _is_identifier(text: str) -> bool:
    """True when the token is an accession/record identifier, not a result."""
    return _IDENTIFIER_RE.fullmatch(text.strip()) is not None


def _is_date_time(text: str) -> bool:
    """True when the token contains a date or timestamp."""
    return _DATE_TIME_RE.search(text) is not None


def _is_plausible_test_name(text: str) -> bool:
    """True when a token plausibly names a laboratory test.

    Rejects pure numbers, ranges, identifiers, dates, units, and table headers
    so that reference ranges and accession numbers can never become test rows.
    """
    token = text.strip()
    if not token or not any(c.isalpha() for c in token):
        return False
    if token.lower() in _TABLE_HEADERS:
        return False
    if len(token) > 60:
        return False
    if _is_unit(token):
        return False
    if _is_identifier(token):
        return False
    return not _is_date_time(token)


def _match_inline_result(text: str) -> LabResult | None:
    """Parse a single inline ``test: value unit (range) flag`` line."""
    if _is_identifier(text) or _is_date_time(text):
        return None
    for pattern in RESULT_PATTERNS:
        match = pattern.match(text)
        if not match:
            continue
        test_name = _strip_noise(match.group("test"))
        if not _is_plausible_test_name(test_name):
            continue

        value_str = _strip_noise(match.group("value"))
        unit = match.group("unit")
        reference_range = match.group("range")
        flag = match.group("flag")

        if unit is None:
            value_str, unit = split_value_and_unit(value_str)

        parsed = parse_numeric_value(value_str)
        # Reject lines that merely *look* like ``test: value`` but are not lab
        # results (e.g. ``Tel: 042-37498557,37498293 Fax: 042-37498550``).
        # A non-numeric value is only accepted for a recognised lab test.
        if parsed.value is None and test_name.lower() not in _KNOWN_TEST_NAMES:
            continue
        if unit:
            unit = normalise_unit(unit)

        return LabResult(
            test_name=test_name,
            value=parsed.value if parsed.value is not None else value_str,
            unit=unit,
            reference_range=_strip_noise(reference_range) if reference_range else None,
            flag=_strip_noise(flag) if flag else None,
            raw_line=text,
        )
    return None


def _box_min_x(box: list[list[float]]) -> float:
    """Left edge of a polygon box."""
    return min(point[0] for point in box)


def _box_min_y(box: list[list[float]]) -> float:
    """Top edge of a polygon box."""
    return min(point[1] for point in box)


def _box_max_y(box: list[list[float]]) -> float:
    """Bottom edge of a polygon box."""
    return max(point[1] for point in box)


def _box_centre_y(box: list[list[float]]) -> float:
    """Vertical centre of a polygon box."""
    return (_box_min_y(box) + _box_max_y(box)) / 2.0


def _cluster_into_rows(lines: list[OCRLine]) -> list[list[OCRLine]]:
    """Group boxed OCR lines into visual rows using vertical position.

    Lines are sorted by vertical centre and merged into the current row while
    their centres are close together. The gap threshold is derived from the
    median box height so it adapts to the document's font size. This
    reconstructs table rows whose cells were emitted out of reading order by
    the OCR engine.
    """
    boxed = [(line, line.box) for line in lines if line.box]
    if not boxed:
        return []

    heights = [_box_max_y(box) - _box_min_y(box) for _, box in boxed]
    median_height = sorted(heights)[len(heights) // 2]
    gap_threshold = max(5.0, median_height * 0.6)

    boxed.sort(key=lambda item: _box_centre_y(item[1]))
    rows: list[list[OCRLine]] = []
    first_row_boxes: list[list[list[float]]] = []
    for line, box in boxed:
        centre = _box_centre_y(box)
        if first_row_boxes and centre - _box_centre_y(first_row_boxes[-1]) < gap_threshold:
            rows[-1].append(line)
        else:
            rows.append([line])
            first_row_boxes.append(box)
    return rows


def _parse_table_row(texts: list[str]) -> LabResult | None:
    """Classify the tokens of one visual table row into a test result.

    Tokens are already in left-to-right reading order. Each token is classified
    as test name, value, unit, or reference range by its content, so the exact
    column order does not need to be known in advance. A row is only accepted
    as a result when it contains both a plausible test name and a numeric value.
    """
    test: str | None = None
    numbers: list[str] = []
    unit: str | None = None
    reference_range: str | None = None

    for raw in texts:
        token = raw.strip()
        if not token:
            continue
        if (
            token.endswith(":")
            or _is_section_header(token)
            or token.lower() in _TABLE_HEADERS
            or _is_identifier(token)
            or _is_date_time(token)
        ):
            continue
        if _RANGE_RE.fullmatch(token):
            reference_range = _strip_noise(token)
            continue
        if _is_unit(token):
            unit = token
            continue
        if _NUMBER_RE.fullmatch(token) or _COMPARATOR_NUMBER_RE.fullmatch(token):
            numbers.append(token)
            continue
        if test is None and _is_plausible_test_name(token):
            test = token

    if test is None or not numbers:
        return None

    # When several numbers appear in a row (e.g. a stray OCR fragment), the
    # rightmost token is the reported result value.
    value_token = numbers[-1]
    parsed = parse_numeric_value(value_token)

    return LabResult(
        test_name=test,
        value=parsed.value if parsed.value is not None else value_token,
        unit=normalise_unit(unit) if unit else None,
        reference_range=reference_range,
        raw_line=" ".join(token.strip() for token in texts if token.strip()),
    )


def _extract_results(
    ocr_lines: list[OCRLine], consumed_lines: set[str]
) -> list[LabResult]:
    """Extract test result rows from OCR lines.

    Inline rows are parsed first; the remaining lines are clustered into table
    rows using their bounding boxes when those are available.
    """
    results: list[LabResult] = []
    remaining: list[OCRLine] = []

    for line in ocr_lines:
        text = line.text.strip()
        if not text or text in consumed_lines:
            continue
        result = _match_inline_result(text)
        if result is not None:
            results.append(result)
        else:
            remaining.append(line)

    if remaining and any(line.box for line in remaining):
        for row in _cluster_into_rows(remaining):
            if len(row) < 2:
                continue
            keyed = [(line, line.box) for line in row if line.box is not None]
            if len(keyed) < 2:
                continue
            keyed.sort(key=lambda item: _box_min_x(item[1]))
            row_sorted = [line for line, _ in keyed]
            result = _parse_table_row([l.text for l in row_sorted])
            if result is not None:
                results.append(result)

    return results


class DeterministicLabReportExtractor:
    """Deterministic regex-and-geometry-based lab-report extractor.

    This implementation requires no external models. It returns an empty but
    valid report when the input is clearly not a lab report, avoiding garbage
    output.
    """

    name: str = "deterministic"

    async def extract(self, ocr_result: OCRResult) -> ExtractionResult:
        """Extract a structured lab report from OCR output."""
        raw_text = ocr_result.raw_text
        ocr_lines = ocr_result.lines or [
            OCRLine(text=line) for line in raw_text.splitlines()
        ]
        lines = [line.text for line in ocr_lines] or raw_text.splitlines()

        meta, consumed_lines = _extract_meta(lines)
        results = _extract_results(ocr_lines, consumed_lines)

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
