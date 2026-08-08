"""OCR image preprocessing and augmentation layer (Phase 3.2).

This package provides deterministic preprocessing operations for document
images and a separate augmentation pipeline for training/evaluation data.
Preprocessing does not perform OCR; it only prepares images for a later OCR
stage.
"""

from app.preprocessing.augmentation import AugmentationPipeline
from app.preprocessing.operations import (
    AdaptiveThreshold,
    ContrastNormalization,
    Denoise,
    Deskew,
)
from app.preprocessing.pipeline import PreprocessingPipeline

__all__ = [
    "AdaptiveThreshold",
    "AugmentationPipeline",
    "ContrastNormalization",
    "Denoise",
    "Deskew",
    "PreprocessingPipeline",
]
