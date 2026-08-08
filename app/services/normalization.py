"""Value, unit, and date normalisation for lab-report extraction.

The canonical forms are documented in the README. Anything that cannot be
confidently parsed is returned verbatim rather than guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation


@dataclass
class ParsedValue:
    """Structured representation of a parsed laboratory value."""

    raw: str
    value: float | None = None
    comparator: str | None = None
    is_range: bool = False
    note: str | None = None


def _remove_thousands_separator(value: str) -> str:
    """Remove comma thousands separators while preserving decimal commas."""
    # Only remove commas that group digits (e.g. 12,500 -> 12500).
    return re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", value)


def _parse_scientific(value: str) -> float | None:
    """Parse values like '1.2 x 10^3' or '1.2x10^3'."""
    match = re.search(
        r"(?P<base>\d+(?:\.\d+)?)\s*[xX×]\s*10\^(?P<exp>-?\d+)",
        value.replace(" ", ""),
    )
    if match:
        base = float(match.group("base"))
        exp = int(match.group("exp"))
        return base * (10**exp)
    return None


def parse_numeric_value(raw_value: str) -> ParsedValue:
    """Parse a laboratory value into a structured form.

    Handles plain numbers, comma-separated thousands, scientific notation,
    comparators (<, >), and simple ranges.

    Returns:
        ParsedValue with the extracted numeric value(s) and the original raw
        text. If parsing fails, ``value`` is ``None`` and ``raw`` is preserved.
    """
    cleaned = raw_value.strip()
    if not cleaned:
        return ParsedValue(raw=cleaned)

    # Range: "0.8 - 1.2" or "0.8 – 1.2" or "0.8 to 1.2"
    range_match = re.match(
        r"^(?P<low>\d+(?:\.\d+)?)\s*(?:[-–—]|to)\s*(?P<high>\d+(?:\.\d+)?)$",
        cleaned,
    )
    if range_match:
        return ParsedValue(
            raw=cleaned,
            value=float(range_match.group("low")),
            is_range=True,
            note="range",
        )

    # Comparator: <0.5, >5, <=0.2, >=10
    comp_match = re.match(r"^(?P<comp>[<>]=?)?\s*(?P<num>.+)$", cleaned)
    comparator = comp_match.group("comp") if comp_match else None
    num_part = comp_match.group("num") if comp_match else cleaned

    # Scientific notation
    sci = _parse_scientific(num_part)
    if sci is not None:
        return ParsedValue(raw=cleaned, value=sci, comparator=comparator)

    # Plain number with optional thousands separators
    num_str = _remove_thousands_separator(num_part).strip()
    try:
        numeric = float(Decimal(num_str))
        return ParsedValue(raw=cleaned, value=numeric, comparator=comparator)
    except (InvalidOperation, ValueError):
        return ParsedValue(raw=cleaned, note="unparseable")


# Common unit aliases mapped to a canonical form (case-insensitive).
UNIT_CANONICAL: dict[str, str] = {
    "gm/dl": "g/dL",
    "g/dl": "g/dL",
    "mg/dl": "mg/dL",
    "mmol/l": "mmol/L",
    "/ul": "/µL",
    "/uL": "/µL",
    "10^3/ul": "10³/µL",
    "10^3/uL": "10³/µL",
    "cells/uL": "cells/µL",
}


def normalise_unit(raw_unit: str) -> str:
    """Return a canonical unit string or the original if no alias matches."""
    key = raw_unit.strip().lower()
    return UNIT_CANONICAL.get(key, raw_unit.strip())


def split_value_and_unit(text: str) -> tuple[str, str | None]:
    """Split a trailing unit from a value string.

    Returns a tuple of (value_part, unit_or_none).
    """
    # Look for an optional comparator, a numeric/scientific expression, and an
    # optional trailing unit.
    match = re.match(
        r"^(?P<value>(?:[<>]=?\s*)?(?:\d[\d\.,]*\s*(?:x\s*10\^-?\d+)?))\s*(?P<unit>[^\s].*?)?$",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if match:
        unit = match.group("unit")
        return match.group("value").strip(), normalise_unit(unit) if unit else None
    return text.strip(), None


# Common date formats attempted in order.
DATE_FORMATS = [
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d.%m.%Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%b %d, %Y",
    "%B %d, %Y",
]


def normalise_date(raw_date: str) -> str:
    """Return ISO-format date (YYYY-MM-DD) or the raw string if unparseable."""
    cleaned = raw_date.strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()  # noqa: DTZ007
        except ValueError:
            continue
    return cleaned
