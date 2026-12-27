# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_ONE_SHADE = 0.7  # part of a drawn image that is background of one shade
_NO_GRAIN = 0.8  # part of a drawn image where neighbouring pixels are equal
_LITTLE_GRAIN = 0.65  # the same for a drawing with three shades, saved as JPEG
_PAGE_LINE = 0.45  # part of the free page width a line of ruled paper covers at least
_MIN_PAGE_LINES = 4  # in one direction
_FAINT = 0.2  # darkness of a mark next to the typical stroke, below which it is background
_SHADE = (8, 110)  # how much darker than paper a shadow is at least, and its darkest level
_DARKER = 6  # levels by which an outline is darker than the shadow it casts, at least
_NEUTRAL = 14  # difference between the colour channels of a grey pixel, at most
_MOSTLY = 0.3  # part of the upper left corner of a shadow that is grey, at most
_MIN_SHADOWS = 2  # one alone may be anything
_PEN_SHARE = 0.8  # where to cut between printed lines and pen, 1.0 being half way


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


def dark_on_light(gray: np.ndarray) -> np.ndarray:
    """Invert images that have light strokes on a dark background."""
    return 255 - gray if float(np.median(gray)) < 110 else gray


def to_gray(bgr: np.ndarray) -> np.ndarray:
    """The picture as every reader here expects it: dark strokes on light, without shadows."""
    gray = dark_on_light(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    return _without_shadows(gray, np.ptp(bgr.astype(np.int16), axis=2) <= _NEUTRAL)


def _without_shadows(gray: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    """
    The picture without the drop shadows of its boxes, which would count as part of them.

    A shadow is a narrow grey band. Up and to the left of it there is a darker outline or box, and
    down and to the right there is only paper.
    """
    if is_paper(gray):
        return gray
    paper = int(np.bincount(gray.ravel(), minlength=256).argmax())
    if paper < 200:
        return gray
    reach = int(np.clip(round(max(gray.shape) / 110), 5, 15)) | 1
    # Without thin strokes. What is left is flat colour: fills, solid marks and shadows.
    flat = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((reach, reach), np.uint8))
    flat = flat.astype(np.int16)
    level = gray.astype(np.int16)
    band = (flat < paper - _SHADE[0]) & (flat > _SHADE[1]) & (level > flat - 2 * _DARKER)
    wide = np.ones((3 * reach + 4, 3 * reach + 4), np.uint8)
    band &= neutral & (cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_OPEN, wide) == 0)
    if not band.any():
        return gray
    above, below, blank = (np.zeros_like(band) for _ in range(3))
    for step in range(1, 2 * reach + 6):
        above[step:, step:] |= level[:-step, :-step] < flat[step:, step:] - _DARKER
        below[:-step, :-step] |= level[step:, step:] < flat[:-step, :-step] - _DARKER
        blank[:-step, :-step] |= level[step:, step:] > paper - 3
    shadow = (band & above & blank & ~below).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(shadow, connectivity=8)
    big = (stats[:, 2:4].max(axis=1) > 4 * reach) & (stats[:, 4] > 6 * reach)
    # A shadow lies around the lower right of its box. Grey behind a word is there all around it.
    _, areas, bounds, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8), connectivity=8)
    for i in np.flatnonzero(big):
        x, y, _w, _h, _size = stats[i]
        row = labels[y : y + stats[i, 3], x : x + stats[i, 2]] == i
        area = int(np.bincount(areas[y : y + stats[i, 3], x : x + stats[i, 2]][row]).argmax())
        x, y, w, h = bounds[area, :4]
        corner = areas[y : y + int(0.3 * h) + 1, x : x + int(0.3 * w) + 1] == area
        big[i] = corner.mean() < _MOSTLY
    big[0] = False
    if big.sum() < _MIN_SHADOWS:
        return gray
    soft = cv2.dilate(big[labels].astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
    soft &= band & ~below
    return np.where(soft, paper, gray).astype(np.uint8)


def preprocess_bgr_to_bin(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Pure preprocessing: takes a BGR image array and returns (gray, bin_img).
    Does NOT write anything to disk. Safe to use in --dry-run.
    """
    gray = to_gray(bgr)
    return gray, binarize(gray)


def binarize(gray: np.ndarray) -> np.ndarray:
    """White strokes on black, thickened a little so that outlines close."""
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
    return cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel, iterations=1)


def is_paper(gray: np.ndarray) -> bool:
    """True for photos and scans. Drawing programs fill the background with even shades."""
    counts = np.bincount(gray.ravel(), minlength=256)
    level = int(counts.argmax())
    if counts[max(level - 1, 0) : level + 2].sum() >= _ONE_SHADE * gray.size:
        return False
    around = np.ones((3, 3), np.uint8)
    grain = cv2.subtract(cv2.dilate(gray, around), cv2.erode(gray, around))
    even = float((grain <= 1).mean())
    if even >= _NO_GRAIN:
        return False
    # A drawing with many filled boxes, saved as JPEG: a few shades, and little grain.
    few = 0
    for _ in range(3):
        level = int(counts.argmax())
        few += counts[max(level - 2, 0) : level + 3].sum()
        counts[max(level - 2, 0) : level + 3] = 0
    return even < _LITTLE_GRAIN or few < _ONE_SHADE * gray.size


def pen_strokes(gray: np.ndarray) -> np.ndarray:
    """Mask of pen strokes on paper, without shadows and printed lines, which are fainter."""
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    paper = cv2.GaussianBlur(paper, (31, 31), 0)
    darkness = cv2.subtract(paper, gray)
    marks = darkness[darkness > 12]
    if marks.size == 0:
        return np.zeros(gray.shape, dtype=bool)
    split, _ = cv2.threshold(marks.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return darkness > _PEN_SHARE * split


def page_lines(
    ink: np.ndarray, boxes: Iterable[tuple[float, float, float, float]] = ()
) -> np.ndarray:
    """
    Mask of the lines of ruled or squared paper, without strokes that cross them.

    They run from one edge of the page to the other, which connectors do not.
    """
    outside = np.ones(ink.shape, dtype=bool)
    for x, y, w, h in boxes:
        # With some room: a box may be found a little smaller than its outline.
        top, left = max(int(y) - 4, 0), max(int(x) - 4, 0)
        outside[top : int(y + h) + 5, left : int(x + w) + 5] = False
    found = []
    for lines, free in ((ink, outside), (ink.T, outside.T)):
        bare = lines & free
        inked = bare.sum(axis=1) / np.maximum(free.sum(axis=1), 1)
        edge = max(lines.shape[1] // 50, 4)
        starts, ends = bare[:, :edge].any(axis=1), bare[:, -edge:].any(axis=1)
        rows = np.flatnonzero((inked > _PAGE_LINE) & starts & ends)
        groups = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1) if len(rows) else []
        thin = [group for group in groups if len(group) <= 5]
        # Frames around steps, and an arrow between them, can look like a few such lines.
        found.append(thin if len(thin) >= _MIN_PAGE_LINES else [])

    mask = np.zeros(ink.shape, dtype=bool)
    for groups, lines, out in zip(found, (ink, ink.T), (mask, mask.T), strict=True):
        for group in groups:
            top, bottom = max(group[0] - 1, 0), min(group[-1] + 1, len(lines) - 1)
            above, below = lines[max(top - 1, 0)], lines[min(bottom + 1, len(lines) - 1)]
            out[top : bottom + 1] |= ~(above | below)
    return mask & ink


def on_blank_paper(gray: np.ndarray) -> np.ndarray:
    """The picture without marks far fainter than its strokes, such as a printed grid."""
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    darkness = cv2.subtract(paper, gray)
    strokes = darkness[darkness > 40]
    if strokes.size == 0:
        return gray
    return np.where(darkness < _FAINT * float(np.median(strokes)), paper, gray)


def fine_ink(gray: np.ndarray) -> np.ndarray:
    """
    Boolean mask of strokes at their true width, for reading lines and arrowheads.

    The binary image above blurs and closes strokes. That helps to find outlines, but it hides
    small arrowheads and joins neighbouring lines.
    """
    if is_paper(gray):
        return pen_strokes(gray)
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
