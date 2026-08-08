"""Composable deterministic preprocessing pipeline."""

import time

import numpy as np

from app.models.preprocessing import PreprocessedImage
from app.preprocessing.base import PreprocessingOperation


class PreprocessingPipeline:
    """Run a sequence of deterministic preprocessing operations.

    The pipeline is intentionally simple and configurable: each operation can
    be enabled or disabled independently. This lets future OCR phases choose
    the appropriate preprocessing for a given document without changing the
    operation implementations.
    """

    def __init__(self, operations: list[PreprocessingOperation] | None = None) -> None:
        self.operations: list[PreprocessingOperation] = operations or []

    def add(self, operation: PreprocessingOperation) -> "PreprocessingPipeline":
        """Append an operation and return ``self`` for fluent chaining."""
        self.operations.append(operation)
        return self

    def apply(self, image: np.ndarray) -> PreprocessedImage:
        """Run all configured operations and return a ``PreprocessedImage``.

        Args:
            image: Input image as a numpy array.

        Returns:
            A ``PreprocessedImage`` containing the processed array and metadata.
        """
        if image.size == 0:
            raise ValueError("Cannot preprocess an empty image")

        original_dimensions = (int(image.shape[1]), int(image.shape[0]))
        processed = image.copy()
        applied: list[str] = []

        start = time.perf_counter()
        for operation in self.operations:
            processed = operation.apply(processed)
            applied.append(operation.name)
        duration_ms = (time.perf_counter() - start) * 1000.0

        processed_dimensions = (int(processed.shape[1]), int(processed.shape[0]))

        return PreprocessedImage(
            image=processed,
            original_dimensions=original_dimensions,
            processed_dimensions=processed_dimensions,
            applied_operations=applied,
            processing_duration_ms=duration_ms,
        )
