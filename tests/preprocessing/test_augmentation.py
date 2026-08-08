"""Tests for the training/evaluation augmentation pipeline."""

import numpy as np
import pytest

from app.preprocessing.augmentation import AugmentationPipeline


def test_augmentation_preserves_shape_and_dtype(sample_image: np.ndarray) -> None:
    augment = AugmentationPipeline(random_seed=42)
    result = augment.apply(sample_image)

    assert result.shape == sample_image.shape
    assert result.dtype == sample_image.dtype
    assert result.size > 0


def test_augmentation_produces_valid_pixel_values(sample_image: np.ndarray) -> None:
    augment = AugmentationPipeline(random_seed=42)
    result = augment.apply(sample_image)

    assert result.min() >= 0
    assert result.max() <= 255


def test_augmentation_is_deterministic_with_seed(sample_image: np.ndarray) -> None:
    augment_a = AugmentationPipeline(random_seed=123)
    augment_b = AugmentationPipeline(random_seed=123)

    result_a = augment_a.apply(sample_image)
    result_b = augment_b.apply(sample_image)

    np.testing.assert_array_equal(result_a, result_b)


def test_augmentation_differs_without_seed(sample_image: np.ndarray) -> None:
    # Even with the same class defaults, two unseeded runs should differ in
    # most cases because Albumentations samples random parameters each call.
    augment = AugmentationPipeline(random_seed=None)
    result_a = augment.apply(sample_image)
    result_b = augment.apply(sample_image)

    assert result_a.shape == result_b.shape
    assert not np.array_equal(result_a, result_b)


def test_blur_only_augmentation(sample_image: np.ndarray) -> None:
    augment = AugmentationPipeline(
        apply_blur=True,
        apply_smudge=False,
        apply_occlusion=False,
        random_seed=7,
    )
    result = augment.apply(sample_image)

    assert result.shape == sample_image.shape
    assert result.dtype == sample_image.dtype


def test_smudge_only_augmentation(sample_image: np.ndarray) -> None:
    augment = AugmentationPipeline(
        apply_blur=False,
        apply_smudge=True,
        apply_occlusion=False,
        random_seed=7,
    )
    result = augment.apply(sample_image)

    assert result.shape == sample_image.shape
    assert result.dtype == sample_image.dtype


def test_occlusion_only_augmentation(sample_image: np.ndarray) -> None:
    augment = AugmentationPipeline(
        apply_blur=False,
        apply_smudge=False,
        apply_occlusion=True,
        random_seed=7,
    )
    result = augment.apply(sample_image)

    assert result.shape == sample_image.shape
    assert result.dtype == sample_image.dtype


def test_empty_image_raises() -> None:
    augment = AugmentationPipeline(random_seed=42)
    with pytest.raises(ValueError, match="empty image"):
        augment.apply(np.array([]))
