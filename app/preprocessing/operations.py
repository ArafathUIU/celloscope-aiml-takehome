"""Deterministic OpenCV-based preprocessing operations.

Each operation is self-contained, accepts a numpy image array, and returns a
numpy image array. Operations are designed to preserve Bengali and English
glyphs for downstream OCR.
"""


from typing import Any

import cv2
import numpy as np

from app.preprocessing.base import PreprocessingOperation


class Deskew(PreprocessingOperation):
    """Correct small rotation angles in document images.

    Uses contour-based minimum-area rectangle estimation to detect the skew
    angle. Rotation is skipped when the detected angle is below a threshold to
    avoid unnecessary resampling.
    """

    name = "deskew"

    def __init__(self, angle_threshold_degrees: float = 1.0) -> None:
        self.angle_threshold_degrees = angle_threshold_degrees

    def apply(self, image: np.ndarray) -> np.ndarray:
        if image.size == 0:
            raise ValueError("Cannot deskew an empty image")

        original_dtype = image.dtype
        original_ndim = image.ndim

        # Work on a grayscale copy for angle detection.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

        # Collect foreground coordinates rather than relying on contour quality.
        coords = np.column_stack(np.where(binary > 0))
        if len(coords) < 10:
            # Not enough content to estimate an angle; return a copy unchanged.
            return image.copy()

        # minAreaRect angle convention differs between OpenCV releases:
        # OpenCV 5.x reports [-90, 0); OpenCV 4.x (pulled in by paddlex via
        # opencv-contrib-python) reports [0, 90]. Normalise both to the acute
        # skew angle that must be corrected in the opposite direction.
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            skew = angle + 90
        elif angle > 45:
            skew = angle - 90
        else:
            skew = angle

        if abs(skew) < self.angle_threshold_degrees:
            return image.copy()

        correction = -skew

        # Rotate around the image centre, expanding the canvas to avoid clipping.
        (height, width) = image.shape[:2]
        centre = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(centre, correction, 1.0)

        cos = abs(rotation_matrix[0, 0])
        sin = abs(rotation_matrix[0, 1])
        new_width = int((height * sin) + (width * cos))
        new_height = int((height * cos) + (width * sin))

        rotation_matrix[0, 2] += (new_width / 2) - centre[0]
        rotation_matrix[1, 2] += (new_height / 2) - centre[1]

        flags = cv2.INTER_LINEAR
        # The OpenCV type stub expects a ``Sequence[float]``; ``Any`` keeps the
        # scalar-vs-tuple runtime behaviour valid across OpenCV versions.
        border_value: Any
        if image.ndim == 2:
            border_value = 255
        else:
            border_value = (255, 255, 255)

        rotated = cv2.warpAffine(
            image,
            rotation_matrix,
            (new_width, new_height),
            flags=flags,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_value,
        )

        # Preserve the original dtype/ndim in the unlikely case warpAffine
        # changed them.
        rotated = rotated.astype(original_dtype)
        if original_ndim == 2 and rotated.ndim == 3:
            rotated = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
        return rotated


class AdaptiveThreshold(PreprocessingOperation):
    """Apply adaptive Gaussian thresholding to handle uneven illumination.

    Produces a binary image while attempting to preserve thin strokes and
    Bengali conjuncts.
    """

    name = "adaptive_threshold"

    def __init__(
        self,
        block_size: int = 15,
        constant: float = 10.0,
    ) -> None:
        if block_size <= 0 or block_size % 2 == 0:
            raise ValueError("block_size must be a positive odd integer")
        self.block_size = block_size
        self.constant = constant

    def apply(self, image: np.ndarray) -> np.ndarray:
        if image.size == 0:
            raise ValueError("Cannot threshold an empty image")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        thresholded = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            self.block_size,
            self.constant,
        )
        return thresholded


class Denoise(PreprocessingOperation):
    """Reduce scanner/photograph noise while preserving text strokes.

    Uses non-local means denoising, which is relatively good at keeping thin
    glyphs intact compared to simple blur-based denoising.
    """

    name = "denoise"

    def __init__(
        self,
        h: float = 10.0,
        template_window_size: int = 7,
        search_window_size: int = 21,
    ) -> None:
        self.h = h
        self.template_window_size = template_window_size
        self.search_window_size = search_window_size

    def apply(self, image: np.ndarray) -> np.ndarray:
        if image.size == 0:
            raise ValueError("Cannot denoise an empty image")

        if image.ndim == 3:
            denoised = cv2.fastNlMeansDenoisingColored(
                image,
                None,
                h=self.h,
                hColor=self.h,
                templateWindowSize=self.template_window_size,
                searchWindowSize=self.search_window_size,
            )
        else:
            denoised = cv2.fastNlMeansDenoising(
                image,
                None,
                h=self.h,
                templateWindowSize=self.template_window_size,
                searchWindowSize=self.search_window_size,
            )
        return denoised


class ContrastNormalization(PreprocessingOperation):
    """Improve local contrast using CLAHE.

    Helps with faded scans, uneven lighting, and low-contrast documents without
    applying a single global contrast curve.
    """

    name = "contrast_normalization"

    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
    ) -> None:
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def apply(self, image: np.ndarray) -> np.ndarray:
        if image.size == 0:
            raise ValueError("Cannot normalize an empty image")

        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid_size,
        )

        if image.ndim == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            normalized = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            normalized = clahe.apply(image)

        return normalized
