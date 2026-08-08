"""Tests for individual deterministic preprocessing operations."""

import numpy as np
import pytest

from app.preprocessing.operations import (
    AdaptiveThreshold,
    ContrastNormalization,
    Denoise,
    Deskew,
)


def test_deskew_leaves_already_straight_image_unchanged(sample_image: np.ndarray) -> None:
    deskew = Deskew(angle_threshold_degrees=1.0)
    result = deskew.apply(sample_image)

    assert result.shape == sample_image.shape
    # A straight image should not be transformed away from its original content.
    np.testing.assert_array_equal(result, sample_image)


def test_deskew_corrects_rotated_image(rotated_image: np.ndarray) -> None:
    deskew = Deskew(angle_threshold_degrees=0.5)
    result = deskew.apply(rotated_image)

    # The rotated fixture was 5 degrees; deskew should change dimensions or
    # content enough to indicate a correction occurred.
    assert result.shape[0] > 0
    assert result.shape[1] > 0
    assert result.shape != rotated_image.shape or not np.allclose(result, rotated_image)


def test_deskew_handles_grayscale() -> None:
    gray = np.full((200, 300), 255, dtype=np.uint8)
    cv2 = pytest.importorskip("cv2")
    cv2.putText(gray, "Test", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)

    deskew = Deskew(angle_threshold_degrees=0.5)
    result = deskew.apply(gray)
    assert result.ndim == 2
    assert result.shape[:2] == gray.shape[:2]


def test_deskew_empty_image_raises() -> None:
    deskew = Deskew()
    with pytest.raises(ValueError, match="empty image"):
        deskew.apply(np.array([]))


def test_adaptive_threshold_produces_binary_image(sample_image: np.ndarray) -> None:
    threshold = AdaptiveThreshold(block_size=15, constant=10)
    result = threshold.apply(sample_image)

    assert result.ndim == 2
    assert result.shape[:2] == sample_image.shape[:2]
    assert set(np.unique(result)).issubset({0, 255})


def test_adaptive_threshold_preserves_dimensions_on_grayscale() -> None:
    cv2 = pytest.importorskip("cv2")
    gray = cv2.cvtColor(np.full((100, 200, 3), 255, dtype=np.uint8), cv2.COLOR_BGR2GRAY)
    threshold = AdaptiveThreshold(block_size=15, constant=10)
    result = threshold.apply(gray)

    assert result.shape == gray.shape


def test_adaptive_threshold_invalid_block_size() -> None:
    with pytest.raises(ValueError, match="positive odd"):
        AdaptiveThreshold(block_size=14)


def test_denoise_preserves_dimensions(sample_image: np.ndarray) -> None:
    denoise = Denoise()
    result = denoise.apply(sample_image)

    assert result.shape == sample_image.shape
    assert result.dtype == sample_image.dtype


def test_denoise_reduces_variance_on_noisy_image(noisy_image: np.ndarray) -> None:
    denoise = Denoise(h=15.0)
    result = denoise.apply(noisy_image)

    assert result.shape == noisy_image.shape
    assert np.var(result.astype(np.float32)) <= np.var(noisy_image.astype(np.float32))


def test_denoise_handles_grayscale() -> None:
    gray = np.random.randint(0, 256, (100, 150), dtype=np.uint8)
    denoise = Denoise()
    result = denoise.apply(gray)

    assert result.shape == gray.shape
    assert result.ndim == 2


def test_contrast_normalization_preserves_dimensions(sample_image: np.ndarray) -> None:
    normalizer = ContrastNormalization()
    result = normalizer.apply(sample_image)

    assert result.shape == sample_image.shape
    assert result.dtype == sample_image.dtype


def test_contrast_normalization_increases_contrast_on_low_contrast(low_contrast_image: np.ndarray) -> None:
    normalizer = ContrastNormalization(clip_limit=3.0)
    result = normalizer.apply(low_contrast_image)

    assert result.shape == low_contrast_image.shape
    assert np.std(result.astype(np.float32)) >= np.std(low_contrast_image.astype(np.float32))


def test_contrast_normalization_handles_grayscale() -> None:
    gray = np.full((100, 200), 128, dtype=np.uint8)
    gray[:, :100] = 140
    gray[:, 100:] = 116
    normalizer = ContrastNormalization()
    result = normalizer.apply(gray)

    assert result.shape == gray.shape
    assert result.ndim == 2


def test_operations_handle_bengali_image(bengali_image: np.ndarray) -> None:
    for operation in (Deskew(), AdaptiveThreshold(), Denoise(), ContrastNormalization()):
        result = operation.apply(bengali_image)
        assert result.size > 0
        assert result.shape[0] > 0 and result.shape[1] > 0


def test_operations_handle_english_image(english_image: np.ndarray) -> None:
    for operation in (Deskew(), AdaptiveThreshold(), Denoise(), ContrastNormalization()):
        result = operation.apply(english_image)
        assert result.size > 0
        assert result.shape[0] > 0 and result.shape[1] > 0


def test_operations_handle_mixed_image(mixed_image: np.ndarray) -> None:
    for operation in (Deskew(), AdaptiveThreshold(), Denoise(), ContrastNormalization()):
        result = operation.apply(mixed_image)
        assert result.size > 0
        assert result.shape[0] > 0 and result.shape[1] > 0
