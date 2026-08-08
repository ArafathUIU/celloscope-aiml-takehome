"""Generate deterministic synthetic document images for preprocessing tests.

These fixtures are intentionally language-agnostic at the pixel level. Images
containing Bengali, English, and mixed text are rendered with system fonts
where available so the preprocessing pipeline can be exercised on realistic
script shapes without requiring real patient data.

Run from the repository root:

    uv run python testdata/preprocessing/generate_fixtures.py
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUTPUT_DIR = Path(__file__).parent
WIDTH, HEIGHT = 800, 600


def _find_font(preferred_names: list[str], fallback_size: int = 24) -> ImageFont.FreeTypeFont:
    """Locate a usable TrueType font on the host system."""
    search_paths: list[Path] = []

    if os.name == "nt":
        windir = os.environ.get("WINDIR", r"C:\Windows")
        search_paths.append(Path(windir) / "Fonts")
    else:
        search_paths.extend([
            Path("/usr/share/fonts"),
            Path("/usr/local/share/fonts"),
            Path.home() / ".fonts",
        ])

    for name in preferred_names:
        for directory in search_paths:
            candidate = directory / name
            if candidate.exists():
                return ImageFont.truetype(str(candidate), fallback_size)

    return ImageFont.load_default()


ENGLISH_FONT = _find_font(["calibri.ttf", "arial.ttf", "DejaVuSans.ttf"], 28)
BENGALI_FONT = _find_font(["vrinda.ttf", "NirmalaUI.ttf", "unicode.ttf"], 30)


def blank_canvas(gray: bool = False) -> np.ndarray:
    """Return a white canvas."""
    shape = (HEIGHT, WIDTH) if gray else (HEIGHT, WIDTH, 3)
    return np.full(shape, 255, dtype=np.uint8)


def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """Convert a PIL RGB image to an OpenCV BGR numpy array."""
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv2_image: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR numpy array to a PIL RGB image."""
    if cv2_image.ndim == 2:
        return Image.fromarray(cv2_image).convert("RGB")
    return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))


def render_text_image(lines: list[tuple[str, ImageFont.FreeTypeFont]]) -> np.ndarray:
    """Render text lines onto a white canvas."""
    image = Image.new("RGB", (WIDTH, HEIGHT), color="white")
    draw = ImageDraw.Draw(image)
    y = 40
    for text, font in lines:
        draw.text((40, y), text, fill="black", font=font)
        y += 50
    return pil_to_cv2(image)


def save(name: str, image: np.ndarray) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_DIR / name), image)


def generate_clean() -> np.ndarray:
    lines = [
        ("Patient Report", ENGLISH_FONT),
        ("Name: Test Patient", ENGLISH_FONT),
        ("Age: 45  Sex: Male", ENGLISH_FONT),
        ("Test: Complete Blood Count", ENGLISH_FONT),
        ("Haemoglobin: 13.5 g/dL", ENGLISH_FONT),
        ("RBC Count: 4.5 million/uL", ENGLISH_FONT),
    ]
    return render_text_image(lines)


def generate_english() -> np.ndarray:
    lines = [
        ("English Report", ENGLISH_FONT),
        ("Glucose: 95 mg/dL", ENGLISH_FONT),
        ("Cholesterol: 180 mg/dL", ENGLISH_FONT),
        ("Triglycerides: 120 mg/dL", ENGLISH_FONT),
    ]
    return render_text_image(lines)


def generate_bengali() -> np.ndarray:
    lines = [
        ("বাংলা রিপোর্ট", BENGALI_FONT),
        ("রোগীর নাম: পরীক্ষা রোগী", BENGALI_FONT),
        ("বয়স: ৪৫  লিঙ্গ: পুরুষ", BENGALI_FONT),
        ("হিমোগ্লোবিন: ১৩.৫ গ্রাম/ডেসিলিটার", BENGALI_FONT),
    ]
    return render_text_image(lines)


def generate_mixed() -> np.ndarray:
    lines = [
        ("Mixed Report / মিশ্র রিপোর্ট", ENGLISH_FONT),
        ("Patient / রোগী: Test", ENGLISH_FONT),
        ("Hb / হিমোগ্লোবিন: 13.5 g/dL", ENGLISH_FONT),
        ("Date / তারিখ: 2024-01-15", ENGLISH_FONT),
    ]
    return render_text_image(lines)


def rotate_image(image: np.ndarray, angle_degrees: float) -> np.ndarray:
    """Rotate an image around its centre, expanding the canvas."""
    (height, width) = image.shape[:2]
    centre = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(centre, angle_degrees, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_width = int((height * sin) + (width * cos))
    new_height = int((height * cos) + (width * sin))
    matrix[0, 2] += (new_width / 2) - centre[0]
    matrix[1, 2] += (new_height / 2) - centre[1]
    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        borderValue=(255, 255, 255),
    )


def add_gaussian_noise(image: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    """Add Gaussian noise to simulate scanner/photograph noise."""
    noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def reduce_contrast(image: np.ndarray, factor: float = 0.4) -> np.ndarray:
    """Reduce contrast by blending the image towards mid-grey."""
    return cv2.addWeighted(image, factor, np.full_like(image, 128), 1 - factor, 0)


def add_uneven_illumination(image: np.ndarray) -> np.ndarray:
    """Simulate a strong side-light gradient."""
    gradient = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    for x in range(WIDTH):
        gradient[:, x] = 1.0 - (x / WIDTH) * 0.7
    gradient = (gradient * 255).astype(np.uint8)
    if image.ndim == 3:
        gradient = cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)
    darkened = cv2.multiply(image, gradient, scale=1 / 255.0)
    return darkened.astype(np.uint8)


def add_motion_blur(image: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    """Apply a horizontal motion blur."""
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(image, -1, kernel)


def add_synthetic_smudge(image: np.ndarray) -> np.ndarray:
    """Draw irregular semi-transparent blobs to simulate ink smudges."""
    smudged = image.copy()
    overlay = smudged.copy()
    rng = np.random.default_rng(seed=42)
    for _ in range(5):
        cx = rng.integers(100, WIDTH - 100)
        cy = rng.integers(100, HEIGHT - 100)
        axes = (rng.integers(30, 80), rng.integers(10, 40))
        angle = rng.integers(0, 180)
        color = (160, 160, 160)
        cv2.ellipse(overlay, (int(cx), int(cy)), axes, int(angle), 0, 360, color, -1)
    cv2.addWeighted(overlay, 0.5, smudged, 0.5, 0, smudged)
    return smudged


def add_synthetic_occlusion(image: np.ndarray) -> np.ndarray:
    """Cover random rectangular regions to simulate stains/folds."""
    occluded = image.copy()
    rng = np.random.default_rng(seed=99)
    for _ in range(6):
        x1 = rng.integers(50, WIDTH - 100)
        y1 = rng.integers(50, HEIGHT - 100)
        x2 = x1 + rng.integers(40, 120)
        y2 = y1 + rng.integers(20, 80)
        color = (200, 200, 200) if image.ndim == 3 else 200
        cv2.rectangle(occluded, (x1, y1), (x2, y2), color, -1)
    return occluded


def main() -> None:
    np.random.seed(0)

    clean = generate_clean()
    save("clean.png", clean)

    save("rotated.png", rotate_image(clean, angle_degrees=5.0))
    save("noisy.png", add_gaussian_noise(clean, sigma=25.0))
    save("low_contrast.png", reduce_contrast(clean, factor=0.4))
    save("uneven_illumination.png", add_uneven_illumination(clean))
    save("blurred.png", add_motion_blur(clean, kernel_size=15))
    save("smudged.png", add_synthetic_smudge(clean))
    save("occluded.png", add_synthetic_occlusion(clean))

    save("english.png", generate_english())
    save("bengali.png", generate_bengali())
    save("mixed.png", generate_mixed())

    print(f"Generated {len(list(OUTPUT_DIR.glob('*.png')))} preprocessing fixtures in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
