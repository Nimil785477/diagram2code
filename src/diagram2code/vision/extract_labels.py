from __future__ import annotations

import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from diagram2code.schema import Node
from diagram2code.vision.preprocess import fine_ink

_LETTER_HEIGHT = 34  # px, a size Tesseract reads well


def _configure_tesseract_cmd(pytesseract) -> None:
    """
    Configure pytesseract to find the tesseract binary cross-platform.

    Priority:
    1) TESSERACT_CMD env var (explicit)
    2) tesseract on PATH
    3) common Windows install locations
    Otherwise: leave default and pytesseract will raise TesseractNotFoundError.
    """
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd:
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return

    which = shutil.which("tesseract")
    if which:
        pytesseract.pytesseract.tesseract_cmd = which
        return

    if os.name == "nt":
        candidates = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]
        for c in candidates:
            if Path(c).exists():
                pytesseract.pytesseract.tesseract_cmd = c
                return


def text_only(gray: np.ndarray) -> np.ndarray | None:
    """
    The writing in a node as black on white, at a size that is easy to read. None if it is empty.

    Outlines and arrows reach the border of the picture, writing does not.
    """
    height, width = gray.shape
    core = gray[height // 5 : height - height // 5, width // 5 : width - width // 5]
    if min(height, width) < 8 or core.size == 0:
        return None
    contrast = cv2.absdiff(gray, np.full_like(gray, int(np.median(core))))
    strongest = float(np.percentile(contrast[contrast > 0], 98)) if contrast.any() else 0.0
    if strongest < 25:
        return None
    ink = (contrast > 0.25 * strongest).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    rim = max(2, round(0.04 * min(height, width)))
    text = np.zeros(count, dtype=bool)
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        gap = min(x, y, width - x - w, height - y - h)
        text[i] = gap > rim and area >= 2 and max(w / width, h / height) < 0.9
    tall = [int(stats[i][3]) for i in range(1, count) if text[i] and stats[i][3] >= 4]
    if not tall:
        return None
    for i in range(1, count):  # long thin strokes are pieces of a slanted outline
        _, _, w, h, area = (int(v) for v in stats[i])
        if max(w, h) > 2.5 * np.median(tall) and area < 0.25 * w * h:
            text[i] = False
    if not text.any():
        return None

    keep = cv2.dilate(text[labels].astype(np.uint8), np.ones((3, 3), np.uint8))
    clean = 255.0 - np.clip(contrast * keep / strongest, 0.0, 1.0) * 255.0
    ys, xs = np.nonzero(keep)
    clean = clean[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8)
    zoom = float(np.clip(_LETTER_HEIGHT / np.percentile(tall, 75), 0.5, 5.0))
    clean = cv2.resize(clean, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(clean, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)


def extract_node_labels(bgr_img, nodes: list[Node]) -> dict[int, str]:
    """
    OCR each node bbox region and return {node_id: text}.

    Safe behavior:
    - If pytesseract isn't installed -> return {}
    - If tesseract isn't available -> return {}
    - If OCR errors on one node -> skip that node
    """
    labels: dict[int, str] = {}

    for n in nodes:
        x, y, w, h = n.bbox
        roi = bgr_img[max(y, 0) : y + h, max(x, 0) : x + w]
        if roi.size == 0:
            continue

        gray = text_only(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
        if gray is None:
            continue

        text = _read(gray, "--psm 6")
        if text is None:
            return {}
        if text:
            labels[n.id] = text

    return labels


def extract_edge_labels(
    gray: np.ndarray, nodes: list[Node], edges: list[tuple[int, int]]
) -> dict[tuple[int, int], str]:
    """
    Short text beside the arrows of a decision, such as Yes and No: {(source, target): text}.

    `gray` has dark strokes on a light background. Returns {} if OCR is not available.
    """
    ways_out = Counter(source for source, _ in edges)
    choices = [edge for edge in edges if ways_out[edge[0]] > 1]
    if not choices:
        return {}
    boxes = {node.id: node.bbox for node in nodes}
    side = float(np.median([min(box[2:]) for box in boxes.values()]))
    paths = {edge: _straight_path(boxes[edge[0]], boxes[edge[1]]) for edge in choices}

    near = []
    for word in _loose_words(gray, list(boxes.values()), side):
        x, y, w, h = word
        middle = np.array([x + w / 2.0, y + h / 2.0])
        for edge, path in paths.items():
            distance = float(np.hypot(*(path - middle).T).min())
            if distance < 0.9 * side + w / 2.0:
                near.append((distance, word, edge))

    found: dict[tuple[int, int], str] = {}
    used: set[tuple[int, int, int, int]] = set()
    for _, word, edge in sorted(near):
        if word in used or edge in found:
            continue
        x, y, w, h = word
        crop = gray[max(y - 3, 0) : y + h + 3, max(x - 3, 0) : x + w + 3]
        zoom = float(np.clip(_LETTER_HEIGHT / h, 0.5, 5.0))
        crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
        text = _read(crop, "--psm 7")
        if text is None:
            return {}
        used.add(word)
        text = " ".join(text.split()).strip("|<>_-—~=*'\"`.,:;/\\ ")
        if sum(c.isalnum() for c in text) >= max(1, 0.6 * len(text)) and len(text) <= 24:
            found[edge] = text
    return found


def _straight_path(a: tuple[int, ...], b: tuple[int, ...]) -> np.ndarray:
    """Points from the border of one box to the border of another."""
    start = np.array([a[0] + a[2] / 2.0, a[1] + a[3] / 2.0])
    end = np.array([b[0] + b[2] / 2.0, b[1] + b[3] / 2.0])
    points = start + np.linspace(0.0, 1.0, 60)[:, None] * (end - start)

    def inside(box: tuple[int, ...]) -> np.ndarray:
        x, y, w, h = box
        across = (points[:, 0] > x) & (points[:, 0] < x + w)
        return across & (points[:, 1] > y) & (points[:, 1] < y + h)

    between = points[~(inside(a) | inside(b))]
    return between if len(between) else points


def _loose_words(
    gray: np.ndarray, boxes: list[tuple[int, ...]], side: float
) -> list[tuple[int, int, int, int]]:
    """Groups of letters outside the nodes, away from lines."""
    ink = fine_ink(gray).astype(np.uint8)
    for x, y, w, h in boxes:
        ink[max(y - 2, 0) : y + h + 3, max(x - 2, 0) : x + w + 3] = 0
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    letters = np.zeros_like(ink)
    for x, y, w, h, area in stats[1:count]:
        if 0.07 * side <= h <= 0.6 * side and w <= 0.8 * side and area >= 0.12 * w * h:
            letters[y : y + h, x : x + w] = 1
    reach = max(3, int(0.14 * side)) | 1
    joined = cv2.morphologyEx(letters, cv2.MORPH_CLOSE, np.ones((3, reach), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    return [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, _ in stats[1:count]
        if h >= 0.1 * side and w >= 0.8 * h and w <= 4 * side
    ]


def _read(image: np.ndarray, config: str) -> str | None:
    """Text in an image, or None if OCR is not installed."""
    try:
        import pytesseract
        from pytesseract import TesseractNotFoundError
    except ImportError:
        return None
    _configure_tesseract_cmd(pytesseract)
    try:
        return pytesseract.image_to_string(image, config=config).strip()
    except TesseractNotFoundError:
        return None
    except Exception:
        return ""
