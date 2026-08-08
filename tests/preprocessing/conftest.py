"""Shared fixtures for preprocessing tests."""

from pathlib import Path

import cv2
import numpy as np
import pytest


def _load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to load fixture image: {path}")
    return image


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent.parent.parent / "testdata" / "preprocessing"


@pytest.fixture
def sample_image(fixtures_dir: Path) -> np.ndarray:
    return _load_image(fixtures_dir / "clean.png")


@pytest.fixture
def rotated_image(fixtures_dir: Path) -> np.ndarray:
    return _load_image(fixtures_dir / "rotated.png")


@pytest.fixture
def noisy_image(fixtures_dir: Path) -> np.ndarray:
    return _load_image(fixtures_dir / "noisy.png")


@pytest.fixture
def low_contrast_image(fixtures_dir: Path) -> np.ndarray:
    return _load_image(fixtures_dir / "low_contrast.png")


@pytest.fixture
def uneven_illumination_image(fixtures_dir: Path) -> np.ndarray:
    return _load_image(fixtures_dir / "uneven_illumination.png")


@pytest.fixture
def bengali_image(fixtures_dir: Path) -> np.ndarray:
    return _load_image(fixtures_dir / "bengali.png")


@pytest.fixture
def english_image(fixtures_dir: Path) -> np.ndarray:
    return _load_image(fixtures_dir / "english.png")


@pytest.fixture
def mixed_image(fixtures_dir: Path) -> np.ndarray:
    return _load_image(fixtures_dir / "mixed.png")
