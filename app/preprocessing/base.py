"""Base abstraction for deterministic preprocessing operations."""

from abc import ABC, abstractmethod

import numpy as np


class PreprocessingOperation(ABC):
    """Abstract base class for a deterministic image-preprocessing step.

    Implementations must be safe for production documents: they should not
    randomly mutate the image and should preserve visual information required
    for Bengali + English OCR.
    """

    name: str

    @abstractmethod
    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply the operation to ``image`` and return the processed array.

        Args:
            image: Input image as a numpy array. May be grayscale (H, W) or
                colour (H, W, C) with dtype ``uint8``.

        Returns:
            The processed image array. Dimensions may change only when the
            operation explicitly requires it (e.g. deskew rotation).
        """
        ...
