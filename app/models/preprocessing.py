"""Domain-neutral models for the OCR preprocessing layer.

Phase 3.2 prepares document images for OCR. These models do not contain OCR
results, confidence scores, or recognised text.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PreprocessedImage:
    """Container for an image that has been through preprocessing.

    The result is intentionally domain-neutral: it holds the processed image
    array plus metadata about the transformation, but no OCR data.
    """

    image: np.ndarray
    original_dimensions: tuple[int, int]
    processed_dimensions: tuple[int, int]
    applied_operations: list[str] = field(default_factory=list)
    processing_duration_ms: float = 0.0

    def __post_init__(self) -> None:
        """Validate that the contained image is a non-empty ndarray."""
        if not isinstance(self.image, np.ndarray):
            raise TypeError("image must be a numpy.ndarray")
        if self.image.size == 0:
            raise ValueError("image array must not be empty")
