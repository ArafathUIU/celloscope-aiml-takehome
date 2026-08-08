"""Training/evaluation augmentation for degraded document images.

This module is intentionally separate from the deterministic production
preprocessing pipeline. It simulates real-world degradations (blur, smudges,
occlusions) so that future OCR models can be trained and evaluated on
adversarial examples.

Do NOT use augmentation on user-uploaded production documents.
"""

from __future__ import annotations

import albumentations as A
import cv2
import numpy as np


class AugmentationPipeline:
    """Configurable augmentation pipeline for document images.

    The pipeline composes blur, smudge-like distortion, and occlusion
    transforms using Albumentations. It is designed for training/evaluation
    data generation, not for production preprocessing.
    """

    def __init__(
        self,
        apply_blur: bool = True,
        apply_smudge: bool = True,
        apply_occlusion: bool = True,
        blur_limit: int = 7,
        smudge_distort_limit: float = 0.3,
        occlusion_max_holes: int = 8,
        occlusion_max_height: int = 20,
        occlusion_max_width: int = 20,
        p: float = 1.0,
        random_seed: int | None = None,
    ) -> None:
        self.apply_blur = apply_blur
        self.apply_smudge = apply_smudge
        self.apply_occlusion = apply_occlusion
        self.random_seed = random_seed

        transforms: list[A.BasicTransform] = []

        if apply_blur:
            transforms.append(
                A.OneOf(
                    [
                        A.MotionBlur(blur_limit=blur_limit, p=1.0),
                        A.GaussianBlur(blur_limit=blur_limit, p=1.0),
                    ],
                    p=1.0,
                )
            )

        if apply_smudge:
            # ElasticTransform and GridDistortion simulate smear/warp artefacts
            # that resemble ink smudges and physical paper distortion.
            transforms.append(
                A.OneOf(
                    [
                        A.ElasticTransform(
                            alpha=1,
                            sigma=50,
                            p=1.0,
                        ),
                        A.GridDistortion(
                            num_steps=5,
                            distort_limit=smudge_distort_limit,
                            p=1.0,
                        ),
                    ],
                    p=1.0,
                )
            )

        if apply_occlusion:
            transforms.append(
                A.CoarseDropout(
                    num_holes_range=(1, occlusion_max_holes),
                    hole_height_range=(10, occlusion_max_height),
                    hole_width_range=(10, occlusion_max_width),
                    fill=255,
                    p=1.0,
                )
            )

        self.transform = A.Compose(transforms, p=p, seed=self.random_seed)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply the configured augmentations to ``image``.

        Args:
            image: Input image as a numpy array. May be grayscale or colour.

        Returns:
            The augmented image array with the same shape and dtype as the
            input (Albumentations preserves shape for these transforms).
        """
        if image.size == 0:
            raise ValueError("Cannot augment an empty image")

        # Albumentations expects colour images in RGB channel order.
        needs_bgr_conversion = image.ndim == 3
        working = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if needs_bgr_conversion else image

        augmented = self.transform(image=working)["image"]

        if needs_bgr_conversion:
            augmented = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)

        return augmented
