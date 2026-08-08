"""Lab-report extraction adapters."""

from app.adapters.extraction.base import LabReportExtractor
from app.adapters.extraction.deterministic import DeterministicLabReportExtractor

__all__ = ["DeterministicLabReportExtractor", "LabReportExtractor"]
