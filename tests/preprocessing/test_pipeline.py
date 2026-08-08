"""Tests for the composable preprocessing pipeline."""

import numpy as np
import pytest

from app.models.preprocessing import PreprocessedImage
from app.preprocessing.operations import (
    AdaptiveThreshold,
    ContrastNormalization,
    Denoise,
    Deskew,
)
from app.preprocessing.pipeline import PreprocessingPipeline


def test_empty_pipeline_returns_copy(sample_image: np.ndarray) -> None:
    pipeline = PreprocessingPipeline()
    result = pipeline.apply(sample_image)

    assert isinstance(result, PreprocessedImage)
    assert result.original_dimensions == (sample_image.shape[1], sample_image.shape[0])
    assert result.processed_dimensions == result.original_dimensions
    assert result.applied_operations == []
    np.testing.assert_array_equal(result.image, sample_image)


def test_pipeline_records_applied_operations(sample_image: np.ndarray) -> None:
    pipeline = (
        PreprocessingPipeline()
        .add(Deskew())
        .add(ContrastNormalization())
        .add(Denoise())
    )
    result = pipeline.apply(sample_image)

    assert result.applied_operations == [
        "deskew",
        "contrast_normalization",
        "denoise",
    ]
    assert result.processing_duration_ms >= 0.0


def test_pipeline_applies_operations_in_order(sample_image: np.ndarray) -> None:
    pipeline = PreprocessingPipeline([ContrastNormalization(), AdaptiveThreshold()])
    result = pipeline.apply(sample_image)

    assert result.applied_operations == ["contrast_normalization", "adaptive_threshold"]
    assert result.image.ndim == 2


def test_pipeline_empty_image_raises() -> None:
    pipeline = PreprocessingPipeline([Denoise()])
    with pytest.raises(ValueError, match="empty image"):
        pipeline.apply(np.array([]))
