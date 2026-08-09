"""PaddleOCR provider adapter.

Requires ``paddleocr`` 3.x and ``paddlepaddle`` 3.x, which are intentionally
not part of the default dependency set (their dependency tree conflicts with
the project's locked environment). Install them separately when the real OCR
path is enabled (``OCR_PROVIDER=paddleocr``):

    uv pip install "paddleocr>=3,<4" "paddlepaddle>=3"

This adapter targets the PaddleOCR 3.x API: ``PaddleOCR`` accepts
``use_textline_orientation`` (the 2.x ``use_angle_cls`` was deprecated) and
inference runs through ``predict`` instead of ``ocr``. Model weights are
downloaded automatically on first use into ``~/.paddlex/official_models``.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.exceptions import ProviderError
from app.models.document import OCRLine, OCRResult


class PaddleOCRProvider:
    """Concrete OCRProvider using PaddleOCR 3.x.

    The PaddleOCR engine and model weights are loaded lazily on first use so
    that importing this module does not require PaddleOCR to be installed and
    building the Docker image does not download models.
    """

    def __init__(
        self,
        lang: str = "en",
        use_angle_cls: bool = True,
        show_log: bool = False,
        enable_mkldnn: bool = False,
    ) -> None:
        self.lang = lang
        # ``use_angle_cls`` is the historical PaddleOCR 2.x parameter name; it
        # maps to ``use_textline_orientation`` in the PaddleOCR 3.x API.
        self.use_angle_cls = use_angle_cls
        # PaddleOCR 3.x removed the ``show_log`` constructor argument (logging
        # is configured globally). The parameter is kept for API compatibility
        # but has no effect.
        self.show_log = show_log
        # PaddlePaddle 3.3.x raises a NotImplementedError for the PP-OCRv6
        # detection model on CPU inference when oneDNN/MKLDNN is enabled, so it
        # is disabled by default.
        self.enable_mkldnn = enable_mkldnn
        self._ocr: Any | None = None

    @property
    def ocr(self) -> Any:
        """Lazy-load and cache the PaddleOCR engine."""
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise ProviderError(
                    "PaddleOCR is not installed. "
                    "Install it with: pip install paddleocr paddlepaddle"
                ) from exc

            try:
                self._ocr = PaddleOCR(
                    lang=self.lang,
                    use_textline_orientation=self.use_angle_cls,
                    enable_mkldnn=self.enable_mkldnn,
                )
            except Exception as exc:
                raise ProviderError(f"Failed to initialise PaddleOCR: {exc}") from exc

        return self._ocr

    def _decode_image(self, image_bytes: bytes) -> np.ndarray:
        """Decode raw image bytes to a numpy array."""
        if not image_bytes:
            raise ValueError("image_bytes must not be empty")

        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode image bytes")
        return image

    @staticmethod
    def _box_centre_y(box: Any) -> float:
        """Return the vertical centre of a bounding box.

        Handles polygon boxes (``[[x, y], ...]``) from PaddleOCR ``dt_polys``
        and flat boxes (``[x1, y1, x2, y2]``) from ``rec_boxes``. Boxes may be
        plain lists or numpy arrays.
        """
        if box is None or len(box) == 0:
            return 0.0
        first = box[0]
        if isinstance(first, (int, float)) or np.isscalar(first):
            return float(box[1] + box[3]) / 2.0 if len(box) >= 4 else 0.0
        return float(sum(point[1] for point in box) / len(box))

    @staticmethod
    def _box_to_points(box: Any) -> list[list[float]] | None:
        """Convert a detection/recognition box to a list of ``[x, y]`` points.

        Handles polygon boxes (``[[x, y], ...]``) from PaddleOCR ``dt_polys``
        and flat boxes (``[x1, y1, x2, y2]``) from ``rec_boxes``. Plain lists
        and numpy arrays are both accepted.
        """
        if box is None or len(box) == 0:
            return None
        first = box[0]
        if isinstance(first, (int, float)) or np.isscalar(first):
            if len(box) < 4:
                return None
            x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        return [[float(point[0]), float(point[1])] for point in box]

    def _ocr_result_to_ocr_lines(self, ocr_result: Any) -> list[OCRLine]:
        """Convert PaddleOCR output to ``OCRLine`` objects ordered top-to-bottom.

        PaddleOCR 3.x returns a list of page dicts containing ``rec_texts``
        (recognised strings), ``rec_scores`` (confidences), and ``dt_polys``
        (detection polygons). The legacy PaddleOCR 2.x shape
        (``[[box, (text, confidence)], ...]``) is also tolerated.
        """
        if not ocr_result:
            return []

        items: list[tuple[float, str, float | None, list[list[float]] | None]] = []
        for page in ocr_result:
            if page is None:
                continue
            if isinstance(page, dict):
                texts = page.get("rec_texts") or []
                scores = page.get("rec_scores") or []
                boxes = page.get("dt_polys") or page.get("rec_boxes") or []
                for index, text in enumerate(texts):
                    box = boxes[index] if index < len(boxes) else None
                    confidence = None
                    if index < len(scores):
                        try:
                            confidence = float(scores[index])
                        except (TypeError, ValueError):
                            confidence = None
                    items.append(
                        (
                            self._box_centre_y(box),
                            str(text),
                            confidence,
                            self._box_to_points(box),
                        )
                    )
            elif isinstance(page, (list, tuple)):
                # Legacy PaddleOCR 2.x format: [[box, (text, confidence)], ...]
                for detection in page:
                    if detection is None or len(detection) < 2:
                        continue
                    box, text_info = detection[0], detection[1]
                    if not isinstance(text_info, (list, tuple)) or len(text_info) < 1:
                        continue
                    confidence = None
                    if len(text_info) >= 2:
                        try:
                            confidence = float(text_info[1])
                        except (TypeError, ValueError):
                            confidence = None
                    items.append(
                        (
                            self._box_centre_y(box),
                            str(text_info[0]),
                            confidence,
                            self._box_to_points(box),
                        )
                    )

        items.sort(key=lambda item: item[0])
        return [
            OCRLine(text=text, confidence=confidence, box=box)
            for _, text, confidence, box in items
        ]

    def _ocr_result_to_lines(self, ocr_result: Any) -> list[str]:
        """Convert PaddleOCR output to text lines ordered top-to-bottom.

        Convenience wrapper around ``_ocr_result_to_ocr_lines`` that discards
        confidence and box metadata. PaddleOCR 3.x returns a list of page dicts
        containing ``rec_texts`` (recognised strings) and ``dt_polys``
        (detection polygons). The legacy PaddleOCR 2.x shape
        (``[[box, (text, confidence)], ...]``) is also tolerated.
        """
        return [line.text for line in self._ocr_result_to_ocr_lines(ocr_result)]

    async def extract(self, image_bytes: bytes) -> OCRResult:
        """Extract raw text from an image using PaddleOCR."""
        image = self._decode_image(image_bytes)

        try:
            ocr_result = self.ocr.predict(image)
        except Exception as exc:
            raise ProviderError(f"OCR extraction failed: {exc}") from exc

        lines = self._ocr_result_to_ocr_lines(ocr_result)
        return OCRResult(
            raw_text="\n".join(line.text for line in lines),
            lines=lines,
            provider="paddleocr",
        )
