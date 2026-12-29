# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Find symbols without an inside: fork and join bars, parallel lines and junction dots.

They are found by how they are drawn, at a size where a typical node is as tall as usual.
"""

from __future__ import annotations

import cv2
import numpy as np

from diagram2code.vision.preprocess import fine_ink, is_paper, page_lines

Box = tuple[float, float, float, float]

_SIDE = 62.0  # px, short side of a typical node at the size used here
_MAX_SIDE = 2600  # px, largest picture to work on
_DARK = 0.45  # part of the way from paper to the darkest strokes that counts as solid
_BAR = (6, 24)  # px, thickness of a bar
_LONG = 42  # px, shortest bar and shortest pair of lines
_ASPECT = 3.6  # length of a bar next to its thickness, at least
_APART = (4, 22)  # px between the two lines of parallel mode
_THIN = 7  # px, thickness of one of these lines, at most, with the lean of a pen
_DOT = (13, 30)  # px, size of a junction dot
_THICKER = 1.4  # thickness of a bar next to that of the arrows, at least
_DOT_THICKER = 2.4  # the same for a dot
_WORDS_IN, _BLANK = 60, 0.015  # levels between words and their box, and their part of a bar
_FULL = 0.94  # part of a solid shape, without its rim, that is dark
_TINY = 12  # px, size below which that says nothing
_CLEAR = 9.0  # px between such a dot and the nearest node


def find_bars(gray: np.ndarray, boxes: list[Box], side: float) -> list[tuple[Box, str]]:
    """(box, "bar", "parallel" or "dot") for every such symbol outside the given nodes."""
    # On photos, thick writing looks like all of these. Only a clear bar counts there.
    paper = is_paper(gray)
    scale = min(_SIDE / side, _MAX_SIDE / max(gray.shape), 4.0)
    smooth = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=smooth)
    nodes = [tuple(v * scale for v in box) for box in boxes]
    solid = _solid(small)
    ink = fine_ink(small)
    ink = (ink & ~page_lines(ink, nodes) | (solid > 0)).astype(np.uint8)
    found: list[tuple[Box, str]] = []
    lines: list[float] = []  # thickness of the thick arrows
    for upright in (False, True):
        for name, search, picture in (("bar", _bars, solid), ("parallel", _pairs, ink)):
            if paper and name == "parallel":
                continue
            turned = picture.T if upright else picture
            around = ink.T if upright else ink
            for x, y, w, h in search(np.ascontiguousarray(turned), np.ascontiguousarray(around)):
                if not paper or w >= 2 * _LONG and w >= 6 * h:
                    found.append(((y, x, h, w) if upright else (x, y, w, h), name))
        turned = np.ascontiguousarray(solid.T if upright else solid)
        for x, y, w, h in _thick_lines(turned):
            if all(_apart((y, x, h, w) if upright else (x, y, w, h), node) for node in nodes):
                lines.append(h)
    # Where arrows are as thick as that, it is a part of one.
    if lines:
        found = [(b, name) for b, name in found if min(b[2:]) > _THICKER * float(np.median(lines))]
    # Cut off at the edge of the picture, an arrow cannot be told from a bar.
    height, width = small.shape
    found = [
        ((x, y, w, h), name)
        for (x, y, w, h), name in found
        if min(x, y) > 2 and x + w < width - 2 and y + h < height - 2
    ]
    thick = float(np.median(lines)) if lines else 0.0
    # An arrowhead at a step is about as large as a dot. Junctions keep a distance.
    ends = [*nodes, *(box for box, _ in found)]
    found += [
        (box, "dot")
        for box in ([] if paper else _dots(solid, ink))
        if all(_apart(_grown(box, _CLEAR), other) for other in ends)
        and max(box[2:]) > _DOT_THICKER * thick  # else two thick arrows meet there
    ]
    kept: list[tuple[Box, str]] = []
    for box, name in found:
        taken = [*nodes, *(other for other, _ in kept)]
        if all(_apart(box, other) for other in taken):
            kept.append((box, name))
    return [(tuple(v / scale for v in box), name) for box, name in kept]


def _solid(gray: np.ndarray) -> np.ndarray:
    """1 where the picture is as dark as its strokes. Thresholds that follow the surroundings
    would hollow out a thick bar."""
    paper = float(np.percentile(gray, 80))
    dark = float(np.percentile(gray, 0.5))
    return (gray < paper - _DARK * (paper - dark)).astype(np.uint8)


def _apart(a: Box, b: Box) -> bool:
    return a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1]


def _grown(box: Box, by: float) -> Box:
    return (box[0] - by, box[1] - by, box[2] + 2 * by, box[3] + 2 * by)


def _bars(solid: np.ndarray, ink: np.ndarray) -> list[Box]:
    """Thick level bars. Arrows that end at them are too thin to stay."""
    return [box for box in _strips(solid) if _touched(ink, *box) and not _is_line(solid, *box)]


def _thick_lines(solid: np.ndarray) -> list[Box]:
    """The straight level parts of arrows that are as thick as a bar."""
    strips = _strips(solid, _BAR[0] - 2)
    return [box for box in strips if _is_line(solid, *box)]


def _strips(solid: np.ndarray, thick: int = _BAR[0]) -> list[tuple[int, int, int, int]]:
    """Solid level strips of this thickness, at least."""
    kernel = np.ones((thick, _LONG // 2), np.uint8)
    body = cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(body)
    return [
        (x, y, w, h)
        for x, y, w, h, area in stats[1:count].tolist()
        if w >= _LONG and h <= _BAR[1] and w >= _ASPECT * h and area > 0.78 * w * h
    ]


def _is_line(solid: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """True for the straight part of an arrow that is as thick as a bar."""
    looks = (_goes_on, _has_wings, _has_corner)
    return any(look(solid, x, y, w, h) for look in looks)


def _has_corner(solid: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """True if a line as thick as this one leaves right at its end, as where an arrow turns."""
    side = round(1.2 * h)
    for columns in (slice(x, x + side), slice(max(x + w - side, 0), x + w)):
        for rows in (slice(max(y - 3 * h, 0), max(y - 2, 0)), slice(y + h + 2, y + 4 * h)):
            part = solid[rows, columns]
            if len(part) >= 2 * h - 2 and part.mean() > 0.65:
                return True
    return False


def _goes_on(solid: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """True for the straight part of a thick arrow, which goes on at one of its ends."""
    rows = slice(max(y - h // 2, 0), y + h + h // 2 + 1)
    beyond = [column for column in (x - 4, x + w + 3) if 0 <= column < solid.shape[1]]
    return any(solid[rows, column].sum() >= 0.6 * h for column in beyond)


def _has_wings(solid: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """True for a thick arrow with an open head: short wings to both sides at one of its ends."""

    def inked(row: int, columns: slice) -> bool:
        return 0 <= row < len(solid) and bool(solid[row, columns].any())

    for columns in (slice(max(x - h, 0), x + 4 * h), slice(x + w - 4 * h, x + w + h)):
        near = [inked(row, columns) for row in (y - h, y + 2 * h - 1)]
        far = [inked(row, columns) for row in (y - 6 * h, y + 7 * h)]
        if all(near) and not any(far):
            return True
    return False


def _touched(ink: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """True if lines come from above or below, but nothing runs along the whole bar."""
    parts = 0
    for row in (y - 6, y + h + 5):
        if 0 <= row < len(ink):
            inked = float(ink[row, x : x + w].mean())
            if inked > 0.5:
                return False
            parts += inked > 0
    return parts > 0


def _pairs(ink: np.ndarray, _around: np.ndarray) -> list[Box]:
    """Two level lines of the same length, close together, with nothing that joins their ends."""
    runs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 13), np.uint8))
    runs = cv2.dilate(runs, np.ones((2, 3), np.uint8))  # a line that leans is drawn in steps
    count, _, stats, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
    lines = [
        (x, y, w, h)
        for x, y, w, h, _ in stats[1:count].tolist()
        if w >= _LONG and h <= _THIN + 2 and w >= 5 * h
    ]
    lines.sort(key=lambda line: line[1])
    boxes = []
    for i, (x, y, w, h) in enumerate(lines):
        twins = [
            other
            for k, other in enumerate(lines)
            if k != i
            and abs(other[0] - x) <= 0.12 * w
            and abs(other[2] - w) <= 0.16 * w
            and abs(other[1] - y) <= 3 * _APART[1]
        ]
        if len(twins) != 1 or twins[0][1] < y:
            continue
        x1, y1, w1, h1 = twins[0]
        gap = y1 - (y + h)
        if not _APART[0] - 3 <= gap <= _APART[1]:
            continue
        left, right = min(x, x1), max(x + w, x1 + w1)
        between = ink[y + h : max(y1, y + h + 1), left:right]
        ends = max(int(0.08 * w), 4)
        if between.any(axis=0)[:ends].mean() > 0.4 or between.any(axis=0)[-ends:].mean() > 0.4:
            continue
        if between.mean() < 0.2 and _touched(ink, left, y, right - left, y1 + h1 - y):
            boxes.append((left, y, right - left, y1 + h1 - y))
    return boxes


def _dots(solid: np.ndarray, ink: np.ndarray) -> list[Box]:
    """Solid round dots where three or more lines meet."""
    found = []
    for side in (9, 13):  # the second one takes off arrowheads that touch a dot
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        body = cv2.morphologyEx(solid, cv2.MORPH_OPEN, disc)
        count, _, stats, _ = cv2.connectedComponentsWithStats(body)
        found += [(*row, 0.4 if side == 9 else 0.62) for row in stats[1:count].tolist()]
    boxes: list[Box] = []
    for x, y, w, h, area, most in found:
        if any(not _apart((x, y, w, h), other) for other in boxes):
            continue
        if not (_DOT[0] <= max(w, h) <= _DOT[1] and max(w, h) <= 1.3 * min(w, h)):
            continue
        if not 0.68 < area / (w * h) < 0.9:
            continue
        if not is_disc(solid, x + (w - 1) / 2, y + (h - 1) / 2, max(w, h) / 2, most):
            continue
        # Corners of an arrowhead look like the ends of lines, but only close by.
        if all(_lines_out(ink, (x, y, w, h), away) >= 3 for away in (5, 10)):
            boxes.append((x, y, w, h))
    return boxes


def _lines_out(ink: np.ndarray, box: Box, away: float) -> int:
    """How many strokes cross a circle around a dot."""
    x, y, w, h = box
    angle = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    reach = max(w, h) / 2 + away
    xs = np.clip(np.rint(x + w / 2 + reach * np.cos(angle)).astype(int), 0, ink.shape[1] - 1)
    ys = np.clip(np.rint(y + h / 2 + reach * np.sin(angle)).astype(int), 0, ink.shape[0] - 1)
    ring = ink[ys, xs] > 0
    return int((ring & ~np.roll(ring, 1)).sum())


def is_disc(solid: np.ndarray, x: float, y: float, radius: float, most: float = 0.4) -> bool:
    """
    True for a disc. An arrowhead has corners that reach out of it.

    `most` is how much of the ring around it may be dark, from lines that end there.
    """
    reach = int(radius + 6)
    left, top = max(int(x) - reach, 0), max(int(y) - reach, 0)
    window = solid[top : int(y) + reach + 1, left : int(x) + reach + 1]
    rows, columns = np.indices(window.shape)
    away = np.hypot(columns + left - x, rows + top - y)
    ring = (away > radius + 1.5) & (away <= radius + 4)
    return window[away <= radius - 1].mean() > 0.93 and window[ring].mean() < most


def solid_shape(gray: np.ndarray, box: Box) -> str | None:
    """ "bar", "parallel" or "dot" for a box that `find_bars` returned, None for other nodes."""
    x, y, w, h = (int(round(v)) for v in box)
    inside = gray[max(y, 0) : y + h, max(x, 0) : x + w]
    if inside.size == 0:
        return None
    long, short = max(w, h), max(min(w, h), 1)
    paper = float(np.percentile(gray, 80))
    dark = float(np.percentile(gray, 0.5))
    solid = float((inside < paper - _DARK * (paper - dark)).mean())
    rim = max(short // 5, 1)
    core = inside[rim : h - rim, rim : w - rim]
    # Words in a dark box are light.
    full = core.size == 0 or float((core < paper - _DARK * (paper - dark)).mean()) > _FULL
    written = core.size and np.abs(core.astype(np.int16) - int(np.median(core))) > _WORDS_IN
    if long >= 2.6 * short and solid > 0.72 and full and np.mean(written) < _BLANK:
        return "bar"
    if long <= 1.35 * short and solid > 0.62 and (full or short < _TINY):
        return "dot"
    if long >= 4 * short:
        lines = inside if w >= h else inside.T
        level = (lines < paper - 0.35 * (paper - dark)).mean(axis=1)
        half = max(len(level) // 2, 1)
        if min(level[:half].max(), level[half:].max()) > 0.45 and level.min() < 0.3:
            return "parallel"
    return None
