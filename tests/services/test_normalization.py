"""Tests for the lab-report value/unit/date normaliser."""

import pytest

from app.services.normalization import (
    normalise_date,
    normalise_unit,
    parse_numeric_value,
    split_value_and_unit,
)


def test_parse_plain_number() -> None:
    parsed = parse_numeric_value("12.5")
    assert parsed.value == pytest.approx(12.5)
    assert parsed.comparator is None
    assert not parsed.is_range


def test_parse_comma_separated_thousands() -> None:
    parsed = parse_numeric_value("12,500")
    assert parsed.value == pytest.approx(12500.0)


def test_parse_less_than_value() -> None:
    parsed = parse_numeric_value("<0.5")
    assert parsed.value == pytest.approx(0.5)
    assert parsed.comparator == "<"


def test_parse_greater_than_value() -> None:
    parsed = parse_numeric_value(">5")
    assert parsed.value == pytest.approx(5.0)
    assert parsed.comparator == ">"


def test_parse_scientific_notation() -> None:
    parsed = parse_numeric_value("1.2 x 10^3")
    assert parsed.value == pytest.approx(1200.0)


def test_parse_compact_scientific_notation() -> None:
    parsed = parse_numeric_value("1.2x10^3")
    assert parsed.value == pytest.approx(1200.0)


def test_parse_range() -> None:
    parsed = parse_numeric_value("0.8 - 1.2")
    assert parsed.value == pytest.approx(0.8)
    assert parsed.is_range


def test_parse_unparseable_preserves_raw() -> None:
    parsed = parse_numeric_value("N/A")
    assert parsed.value is None
    assert parsed.raw == "N/A"


def test_normalise_unit_aliases() -> None:
    assert normalise_unit("gm/dl") == "g/dL"
    assert normalise_unit("g/dL") == "g/dL"
    assert normalise_unit("mg/dl") == "mg/dL"
    assert normalise_unit("mmol/l") == "mmol/L"
    assert normalise_unit("10^3/uL") == "10³/µL"


def test_normalise_unit_unknown_preserved() -> None:
    assert normalise_unit("custom") == "custom"


def test_split_value_and_unit() -> None:
    value, unit = split_value_and_unit("13.2 g/dL")
    assert value == "13.2"
    assert unit == "g/dL"


def test_split_value_and_unit_no_unit() -> None:
    value, unit = split_value_and_unit("13.2")
    assert value == "13.2"
    assert unit is None


def test_normalise_date_iso() -> None:
    assert normalise_date("2024-01-15") == "2024-01-15"


def test_normalise_date_common_formats() -> None:
    assert normalise_date("15-01-2024") == "2024-01-15"
    assert normalise_date("15/01/2024") == "2024-01-15"


def test_normalise_date_unparseable_preserved() -> None:
    assert normalise_date("unknown") == "unknown"
