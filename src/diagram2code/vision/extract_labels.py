# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

from __future__ import annotations

import os
import re
import shutil
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np

from diagram2code.schema import Node
from diagram2code.vision.patches import overlap
from diagram2code.vision.preprocess import fine_ink

Box = tuple[int, int, int, int]

_LETTER_HEIGHT = 34  # px, a size Tesseract reads well
_FEW_LETTERS = 1.3  # width next to height, up to which the writing can be a single letter
_OPPOSITE = {"yes": "no", "true": "false", "y": "n", "ok": "not ok"}
_OPPOSITE |= {no: yes for yes, no in _OPPOSITE.items()}
_ANSWERS = {*_OPPOSITE, "si", "sí", "sim", "não", "nao", "ja", "nej", "oui", "non", "nein"}
_NEARLY = {
    "yes": re.compile(r"[yv][eaocpr][scear5]|[yv]es|es|yes[a-z]"),
    "no": re.compile(r"n[oan0ce]|[mh]o|ino|non"),
    "true": re.compile(r"[tifl]?ru[ecs]"),
    "false": re.compile(r"f[ao][l.]?[s.]?e|[ft]al[s5]e|fals"),
}
# Another way to read text, for where Tesseract cannot be started as a program, as in a browser:
# (black on white image, page segmentation mode, least_sure) -> text
read_with: Callable[[np.ndarray, int, int], str] | None = None

_LETTER = (0.4, 1.3)  # width of a lone letter next to its height
_SURE = 45  # of 100, for text beside arrows. Bits of lines are easily taken for a letter there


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
        height, width = gray.shape
        if not text and width < _FEW_LETTERS * height:
            text = _one_letter(_read(gray, "--psm 10") or "")
        if text:
            labels[n.id] = text

    return labels


def _one_letter(text: str) -> str:
    """What the reader for single characters found, or nothing if it is not one or two letters."""
    text = text.strip(" .,:;'`|_-")
    return text if text.isalnum() and len(text) <= 2 else ""


def extract_edge_labels(
    gray: np.ndarray,
    nodes: list[Node],
    edges: list[tuple[int, int]],
    trails: dict[tuple[int, int], np.ndarray] | None = None,
    places: dict[tuple[int, int], tuple[int, int, int, int]] | None = None,
    patches: Sequence[tuple[int, int, int, int]] = (),
) -> dict[tuple[int, int], str]:
    """
    Text and signs beside arrows, such as Yes, 3 days or >= 10: {(source, target): text}.

    `gray` has dark strokes on a light background. `trails` are points along the arrows, where
    known. The arrows are taken out of the picture first, because text often touches them.
    `places` is filled with the box of every text that is found. `patches` are pale rectangles
    with words that lie on arrows, cleared by `words_on_patches`.
    Returns {} if OCR is not available.
    """
    if not edges:
        return {}
    boxes = {node.id: node.bbox for node in nodes}
    side = float(np.median([min(box[2:]) for box in boxes.values()]))
    ways_out = Counter(source for source, _ in edges)
    ways = {}
    for edge in edges:
        known = (trails or {}).get(edge)
        straight = _straight_path(boxes[edge[0]], boxes[edge[1]])
        ways[edge] = straight if known is None else known
    if trails:
        gray = _without_lines(gray, trails.values(), 0.45 * side, patches)

    near = []
    for x, y, w, h in patches:
        for edge, path in ways.items():
            if _gap(path, (x, y, w, h)) == 0:
                # Below zero, so before all other words, and the arrow through its middle first
                off = float(np.hypot(*(path - (x + w / 2, y + h / 2)).T).min())
                near.append((off / (off + side) - 1, (x, y, w, h), edge))
    for word in _loose_words(gray, list(boxes.values()), side):
        if any(overlap(word, patch) for patch in patches):
            continue
        for edge, path in ways.items():
            distance = _gap(path, word)
            # Beside a decision text belongs to an arrow. Elsewhere it may be a remark.
            if distance < (0.75 if ways_out[edge[0]] > 1 else 0.4) * side:
                near.append((distance, word, edge))

    near = _answers_first(near, ways_out, side)

    found: dict[tuple[int, int], str] = {}
    unsure: dict[tuple[int, int], tuple[str, tuple[int, int, int, int]]] = {}
    words: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    used: set[tuple[int, int, int, int]] = set()
    for distance, word, edge in sorted(near):
        if word in used or edge in found:
            continue
        x, y, w, h = word
        crop = _without_stubs(gray[max(y - 3, 0) : y + h + 3, max(x - 3, 0) : x + w + 3])
        lines = max(round(h / max(0.45 * side, 1)), _count_lines(crop), 1)
        zoom = float(np.clip(_LETTER_HEIGHT * lines / h, 0.5, 5.0))
        crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
        text = _read(crop, "--psm 6" if lines > 1 else "--psm 7", least_sure=_SURE)
        if text is None:
            return {}
        used.add(word)
        text = _arrow_text(text, 80 if distance < 0 else 48)
        if not text and ways_out[edge[0]] == 2 and _LETTER[0] * h < w < _LETTER[1] * h:
            text = _arrow_text(_read(crop, "--psm 10") or "")  # a lone Y or N
            text = text if text in ("Y", "N") else ""
        text = _answer(text) if text and ways_out[edge[0]] > 1 else text
        # What is left of an arrow can look like a letter. A clear word a bit further away wins.
        if ways_out[edge[0]] > 1 and len(text) <= 2 and text.lower() not in _ANSWERS:
            if text or ways_out[edge[0]] == 2:
                known = unsure.get(edge)
                if known is None or text and not known[0]:
                    unsure[edge] = (text, word)
        # One or two letters are a bit of the arrow, unless they are a No. So is a sign on it.
        elif text and (
            len(text) > 2 or text.lower() in _ANSWERS or distance > 2 and not text.isalpha()
        ):
            found[edge] = text
            words[edge] = word
    for edge, (text, word) in unsure.items():
        if edge not in found:
            found[edge] = text
            words[edge] = word
    for (source, target), text in list(found.items()):
        # Next to a clear Yes, a word that cannot be read on the only other way out is a No.
        others = [e for e in edges if e[0] == source and e[1] != target]
        known = found.get(others[0], "") if len(others) == 1 else ""
        is_part = len(known) > 1 and len(text) == 1 or text.lower() not in _ANSWERS
        if known.lower() in _OPPOSITE and len(text) <= 2 and is_part:
            answer = _OPPOSITE[known.lower()]
            is_loud = known.isupper() and len(known) > 1
            answer = answer.upper() if is_loud else answer
            found[(source, target)] = (
                answer[0].upper() + answer[1:] if known[0].isupper() else answer
            )
    found = {edge: text for edge, text in found.items() if text}
    if places is not None:
        places.update({edge: words[edge] for edge in found})
    return found


def _answers_first(
    near: list[tuple[float, Box, tuple[int, int]]], ways_out: Counter[int], side: float
) -> list[tuple[float, Box, tuple[int, int]]]:
    """
    Leave a word to the way out of a decision, if it is the nearest one there.

    An arrow from elsewhere may end right at that word, on its way to the next step.
    """
    nearest: dict[tuple[int, int], tuple[float, Box]] = {}
    for distance, word, edge in near:
        if ways_out[edge[0]] > 1:
            nearest[edge] = min(nearest.get(edge, (np.inf, word)), (distance, word))
    kept = {word for distance, word in nearest.values() if distance < 0.3 * side}
    return [n for n in near if n[1] not in kept or ways_out[n[2][0]] > 1]


def _count_lines(crop: np.ndarray) -> int:
    """How many lines of text there are, with free space between them."""
    inked = (crop < int(crop.max()) - 40).any(axis=1).astype(np.int8)
    turns = np.flatnonzero(np.diff(np.concatenate([[0], inked, [0]])))
    heights = turns[1::2] - turns[::2]
    return int((heights > 0.5 * heights.max()).sum()) if len(heights) else 0


def _without_stubs(crop: np.ndarray) -> np.ndarray:
    """A word without the ends of the line that it is written on, which reach in from the sides."""
    ink = (crop < int(crop.max()) - 40).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    height, width = crop.shape
    clean = crop.copy()
    for i in range(1, count):
        x, _, w, h, _ = stats[i]
        if (x == 0 or x + w == width) and h < 0.4 * height:
            clean[cv2.dilate((labels == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 255
    return clean


def read_words(gray: np.ndarray, side: float) -> str:
    """Text in a part of a picture, without lines that run through it. Empty if there is none."""
    if min(gray.shape[:2], default=0) < 6:
        return ""
    words = _loose_words(gray, [], side)
    if not words:
        return ""
    left, top = min(w[0] for w in words), min(w[1] for w in words)
    right, bottom = max(w[0] + w[2] for w in words), max(w[1] + w[3] for w in words)
    crop = np.full((bottom - top + 6, right - left + 6), 255, np.uint8)
    for x, y, w, h in words:
        crop[y - top + 3 : y - top + 3 + h, x - left + 3 : x - left + 3 + w] = gray[
            y : y + h, x : x + w
        ]
    zoom = float(np.clip(_LETTER_HEIGHT / float(np.median([w[3] for w in words])), 0.5, 5.0))
    crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    crop = cv2.copyMakeBorder(crop, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
    text = _arrow_text(_read(crop, "--psm 6", least_sure=_SURE) or "")
    return text if sum(c.isalnum() for c in text) >= 2 else ""


def _answer(text: str) -> str:
    """Yes or No where the reading is only a letter off."""
    if text.lower() in _ANSWERS:
        return text
    for answer, near in _NEARLY.items():
        if near.fullmatch(text.lower()):
            return answer.capitalize() if text[0].isupper() else answer
    return text


def _arrow_text(text: str, most: int = 48) -> str:
    """What was read beside an arrow, or nothing if it is only stray marks."""
    text = " ".join(text.split()).strip("|_—~*'\"`“”‘’.,:;/\\ ")
    if text in {"+", "=", "<", ">", "?", "!", "%", "#", "&"}:
        return text
    text = re.sub(r"[\s<>=-]+$", "", text)  # what is left of an arrowhead behind the word
    text = text.strip("-") if not text[:2].strip("-").isdigit() else text.rstrip("-")
    if not any(c.isalnum() for c in text) or len(text) > most:
        return ""
    letters = sum(c.isalnum() or c in "<>=!+%?&" for c in text)
    return text if letters >= 0.6 * len(text.replace(" ", "")) else ""


def _without_lines(
    gray: np.ndarray,
    trails: Iterable[np.ndarray],
    reach: float,
    patches: Iterable[tuple[int, int, int, int]] = (),
) -> np.ndarray:
    """
    The picture with arrows painted over in the colour of the page around them.

    Around its tip, within `reach` pixels, all ink that hangs on an arrow is its head.
    """
    ink = fine_ink(gray).astype(np.uint8)
    depth = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    _, strokes, sizes, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    lines = np.zeros(gray.shape, np.uint8)
    letters = np.zeros(gray.shape, bool)
    for trail in trails:
        points = np.rint(trail).astype(np.int32)
        inside = (points >= 0).all(axis=1) & (points < gray.shape[::-1]).all(axis=1)
        points = points[inside]
        if len(points) < 6:
            continue
        at = (points[:, 1], points[:, 0])
        width = max(int(round(2 * float(np.median(depth[at])))) + 2, 3)
        line = np.zeros(gray.shape, np.uint8)
        cv2.polylines(line, [points.reshape(-1, 1, 2)], False, 1, width)
        lines |= line
        # A word may be written on the line, which stops before it and goes on after it.
        ends = strokes[(points[[0, 2, 4, -5, -3, -1], 1], points[[0, 2, 4, -5, -3, -1], 0])]
        for stroke in np.setdiff1d(strokes[line > 0], [0, *ends]):
            left, top, wide, high, area = sizes[stroke]
            # A small letter on a thick line is no larger than a dash, but a dash has no holes.
            is_letter = max(wide, high) > 1.6 * width or (
                min(wide, high) > 0.7 * width and area < 0.75 * wide * high
            )
            if high <= 1.3 * reach and wide <= 2.2 * reach and is_letter:
                for part in _same_word(sizes, stroke):
                    letters |= strokes == part
        x, y = points[-1]
        window = np.s_[
            max(y - int(reach), 0) : y + int(reach), max(x - int(reach), 0) : x + int(reach)
        ]
        mine = np.isin(strokes[window], np.setdiff1d(strokes[at], [0])).astype(np.uint8)
        lines[window] |= cv2.dilate(mine, np.ones((3, 3), np.uint8))
    lines[letters] = 0
    for x, y, w, h in patches:
        lines[y : y + h, x : x + w] = 0
    # Wider than an arrowhead, or the middle of a large one would stay.
    room = max(15, round(0.7 * reach)) | 1
    page = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((room, room), np.uint8))
    return np.where(lines > 0, page, gray)


def _same_word(sizes: np.ndarray, first: int) -> list[int]:
    """The strokes in a row with this one, as close and as high as the letters of a word."""
    word, seen = [first], {0, first}
    for stroke in word:
        x, y, w, h, _ = sizes[stroke]
        room = 0.6 * h
        left, top, wide, high = sizes[:, 0], sizes[:, 1], sizes[:, 2], sizes[:, 3]
        beside = (left <= x + w + room) & (left + wide >= x - room)
        level = np.minimum(top + high, y + h) - np.maximum(top, y) > 0.5 * np.minimum(high, h)
        alike = (high > 0.4 * h) & (high < 2.5 * h) & (wide < 4 * h)
        new = [int(i) for i in np.flatnonzero(beside & level & alike) if i not in seen]
        word += new
        seen.update(new)
    return word


def _gap(path: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Free space between a path and the nearest side of a box."""
    x, y, w, h = box
    dx = np.maximum(np.maximum(x - path[:, 0], path[:, 0] - x - w), 0.0)
    dy = np.maximum(np.maximum(y - path[:, 1], path[:, 1] - y - h), 0.0)
    return float(np.hypot(dx, dy).min())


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
        if max(0.045 * side, 4) <= h <= 0.6 * side and w <= 0.8 * side and area >= 0.12 * w * h:
            letters[y : y + h, x : x + w] = 1
    reach = max(3, int(0.14 * side)) | 1
    joined = cv2.morphologyEx(letters, cv2.MORPH_CLOSE, np.ones((3, reach), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    words = [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, _ in stats[1:count]
        if h >= max(0.06 * side, 5) and w >= 0.5 * h and w <= 5 * side
    ]
    return _lines_together(sorted(words, key=lambda word: word[1]))


def _lines_together(words: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Join a second line of text with the one above it."""
    joined: list[tuple[int, int, int, int]] = []
    for x, y, w, h in words:
        for i, (left, top, wide, high) in enumerate(joined):
            shared = min(x + w, left + wide) - max(x, left)
            if -0.3 * h < y - top - high < 0.7 * h and shared > 0.5 * min(w, wide):
                right, bottom = max(x + w, left + wide), max(y + h, top + high)
                joined[i] = (min(x, left), top, right - min(x, left), bottom - top)
                break
        else:
            joined.append((x, y, w, h))
    return joined


def _read(image: np.ndarray, config: str, least_sure: int = 0) -> str | None:
    """
    Text in an image, or None if OCR is not installed.

    With `least_sure`, from 0 to 100, words that are only a guess are left out.
    """
    if read_with is not None:
        return read_with(image, int(config.split()[-1]), least_sure)
    try:
        import pytesseract
        from pytesseract import TesseractNotFoundError
    except ImportError:
        return None
    _configure_tesseract_cmd(pytesseract)
    try:
        if not least_sure:
            return pytesseract.image_to_string(image, config=config).strip()
        found = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
        words = zip(found["text"], found["conf"], strict=True)
        return " ".join(word for word, sure in words if word.strip() and float(sure) >= least_sure)
    except TesseractNotFoundError:
        return None
    except Exception:
        return ""
