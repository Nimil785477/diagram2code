from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessResult:
    original_path: Path
    output_path: Path
    image_gray: np.ndarray
    image_bin: np.ndarray


def flatten_to_bgr(image: np.ndarray) -> np.ndarray:
    """8-bit BGR on white. Diagram tools often export PNGs with a transparent background."""
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3:].astype(np.float32) / 255.0
        return np.rint(image[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return image[:, :, :3]


def read_image(path: str | Path) -> np.ndarray | None:
    """Read an image as BGR on white, or None if it cannot be decoded."""
    # imdecode instead of imread: imread fails on non-ASCII paths on Windows.
    raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    return None if image is None else flatten_to_bgr(image)


def preprocess_bgr_to_bin(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Pure preprocessing: takes a BGR image array and returns (gray, bin_img).
    Does NOT write anything to disk. Safe to use in --dry-run.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(np.median(gray)) < 110:  # light strokes on a dark background
        gray = 255 - gray
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Robust to uneven lighting (phone photos)
    bin_img = cv2.adaptiveThreshold(
        gray_blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        7,
    )

    # Light text on a coloured box makes the colour around it look dark. Compare with the
    # surroundings once thin light strokes are gone: a real stroke is still darker, flat
    # colour is not.
    without_text = cv2.morphologyEx(gray_blur, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    surroundings = cv2.GaussianBlur(without_text, (31, 31), 0)
    bin_img[gray_blur.astype(np.int16) > surroundings.astype(np.int16) - 4] = 0

    # Close tiny gaps in strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel, iterations=1)

    return gray, bin_img


def fine_ink(gray: np.ndarray) -> np.ndarray:
    """
    Boolean mask of strokes at their true width, for reading lines and arrowheads.

    The binary image above blurs and closes strokes. That helps to find outlines, but it hides
    small arrowheads and joins neighbouring lines.
    """
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    return mask > 0


def preprocess_image(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    write_debug: bool = True,
) -> PreprocessResult:
    """
    File-based preprocessing: reads the image, computes binarization,
    and (optionally) writes preprocessed.png to out_dir.

    write_debug=False is used by CLI --no-debug to avoid writing debug artifacts.
    """
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = read_image(input_path) if input_path.is_file() else None
    if img is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    gray, bin_img = preprocess_bgr_to_bin(img)

    out_path = out_dir / "preprocessed.png"
    if write_debug:
        cv2.imwrite(str(out_path), bin_img)

    return PreprocessResult(
        original_path=input_path,
        output_path=out_path,
        image_gray=gray,
        image_bin=bin_img,
    )
