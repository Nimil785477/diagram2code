# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Find the nodes of a diagram, printed or drawn by hand, whatever its size.

A model decides what is a node. Pictures made by a program are also read with fixed rules, which
find most outlines and place them to the pixel, where the model is a little off.

Thin outlines break up when a picture is small, and letters look like boxes when it is large. So
the picture is first brought to a size where nodes are about as tall as the detectors expect,
and then read a few times. Each reading misses a few outlines, but rarely the same ones.
"""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

from diagram2code.schema import Node
from diagram2code.vision.detect_shapes import detect_rectangles
from diagram2code.vision.find_bars import find_bars, is_disc
from diagram2code.vision.node_model import likely_nodes, node_scores
from diagram2code.vision.preprocess import binarize, fine_ink, is_paper, on_blank_paper, page_color

Box = tuple[float, float, float, float]

_FIRST_LOOK = (900, 1500, 500)  # px, long side of the picture, for a first idea of node size
_NODE_SIDES = (45, 62)  # px, short side of a typical node in the readings that count
_SMALL_SIDE = 130  # px, the same for a reading that only looks for small start and end marks
_MAX_SIDE = 2600  # px, largest picture to work on
_TIP = 0.08  # part of its width or height that a diamond may reach beyond the box found
_MAX_RIM = 9  # px a solid shape may reach beyond the box found inside it
_SAME = 0.5  # shared part of the smaller box above which two boxes are one node
_ALIKE = 0.2  # part by which the sides of two boxes of one size differ, at most
_TWINS = 0.6  # intersection over union above which model and rules mean the same node
_RULED_OUT = -5.0  # score below which the model is sure that something is not a node
_DOUBTED = -2.0  # the same, where the rules find many things that the model does not
_SURE = 2.0  # score above which a shape without text is a node, not a gap between lines
_CERTAIN = 4.0  # score above which it is sure that it is one
_LIKELY = 1.0  # score from which a node counts that the rules do not find, such as a triangle
_SPECK = 0.3  # part of the usual side of a node, below which a mark is dirt on the paper
_LETTER = 0.24  # the same in a drawn chart, below which a mark is a letter such as an o
_HEAD = 0.36  # height of a large arrowhead next to that of a node
_TOUCH = 4.0  # px between an arrowhead and the node it points at, at most
_COLOURED = 14  # levels between the page and a filled shape, at least
_FULL = 0.55  # part of the middle of a filled shape, apart from white words, in another colour
_ENOUGH = 12  # largest nodes to take the usual side from, or many specks would hide it
_MOST = 0.82  # part of the nodes that model and rules must agree on


def detect_nodes(gray: np.ndarray) -> list[Node]:
    """Nodes in a grayscale image with dark strokes on a light background."""
    boxes = [tuple(float(v) for v in box) for box in likely_nodes(gray)]
    # Decided once, on the picture as it came: resizing smooths the grain of a photo away.
    paper = is_paper(gray)
    if not paper:
        boxes = _agreed(gray, _without_heads(boxes), _without_heads(_outlined(gray)))
    boxes = _without_heads(boxes)
    if not boxes:
        return []
    if not paper:
        boxes = _whole_fills(gray, boxes)
    side = float(np.median(sorted((min(box[2:]) for box in boxes), reverse=True)[:_ENOUGH]))
    # Charts with many small circles have nodes of two sizes. The larger ones count for marks.
    large = float(np.percentile([min(box[2:]) for box in boxes], 75))
    for box in _dots(gray, _NODE_SIDES[-1] / side):
        # Next to a large node a small dot is an arrowhead, and so is one with its tip at a node.
        near = _around(box, 0.9 * box[2])
        if box[2] > _SPECK * large and all(_shared(near, other) == 0.0 for other in boxes):
            boxes.append(box)
    if paper:
        boxes = [box for box in boxes if min(box[2:]) > _SPECK * side]
    ink = fine_ink(gray)
    if not paper:
        boxes = [_to_tips(ink, box) for box in boxes]
    whole = [tuple(int(round(v)) for v in _to_outer_edge(ink, box)) for box in boxes]
    whole += [tuple(int(round(v)) for v in box) for box, _ in find_bars(gray, boxes, large)]
    return [Node(i, box) for i, box in enumerate(sorted(whole))]


def _whole_fills(gray: np.ndarray, boxes: list[Box]) -> list[Box]:
    """Boxes of filled shapes, grown to all of the shape. Tips of diamonds are often left out."""
    page = int(page_color(gray)[0])
    on_page = cv2.absdiff(gray, np.full_like(gray, page)) > _COLOURED
    grown = []
    for x, y, w, h in boxes:
        ground = _ground(gray, (x, y, w, h))
        drawn = on_page
        if ground is not None and abs(ground - page) > _COLOURED:  # a lane with a colour of its own
            drawn = cv2.absdiff(gray, np.full_like(gray, ground)) > _COLOURED
        inside = drawn[int(y + 0.3 * h) : int(y + 0.7 * h) + 1, int(x + 0.3 * w) : int(x + 0.7 * w)]
        if inside.size == 0 or inside.mean() < _FULL:
            grown.append((x, y, w, h))
            continue
        middle = int(x + w / 2), int(y + h / 2)
        drawn[int(y + 0.2 * h) : int(y + 0.8 * h), int(x + 0.2 * w) : int(x + 0.8 * w)] = True
        left = _beyond(drawn.T[::-1], len(drawn.T) - 1 - x, middle[1], h, 0.3 * w)
        right = _beyond(drawn.T, x + w - 1, middle[1], h, 0.3 * w)
        up = _beyond(drawn[::-1], len(drawn) - 1 - y, middle[0], w, 0.3 * h)
        down = _beyond(drawn, y + h - 1, middle[0], w, 0.3 * h)
        # A lane, which goes on past the box, has the corners too. Those of a diamond are blank.
        ends = max(left, right) >= 0.3 * w - 1 or max(up, down) >= 0.3 * h - 1
        corners = [(x - left, y - up), (x + w + right, y - up)]
        corners += [(x - left, y + h + down), (x + w + right, y + h + down)]
        if ends and _inked(drawn, np.array(corners)).sum() > 2:
            grown.append((x, y, w, h))
            continue
        grown.append((x - left, y - up, w + left + right, h + up + down))
    return grown


def _ground(gray: np.ndarray, box: Box) -> int | None:
    """The shade all around a box, or None if there is no such shade."""
    x, y, w, h = box
    near, far = 0.3 * min(w, h), 0.45 * min(w, h)
    left, top = max(int(x - far), 0), max(int(y - far), 0)
    part = gray[top : int(y + h + far) + 1, left : int(x + w + far) + 1]
    ring = np.ones(part.shape, bool)
    ring[
        max(int(y - near) - top, 0) : int(y + h + near) + 1 - top,
        max(int(x - near) - left, 0) : int(x + w + near) + 1 - left,
    ] = False
    shades = np.bincount(part[ring], minlength=256)
    level = int(shades.argmax())
    alike = shades[max(level - 3, 0) : level + 4].sum()
    return level if alike > 0.6 * max(shades.sum(), 1) else None


def _beyond(drawn: np.ndarray, end: float, middle: int, wide: float, most: float) -> int:
    """
    How many rows a shape goes on below `end`.

    A tip gets narrower row by row. At a flat side all of it ends at once, except for an arrow.
    """

    def width(row: int) -> int:
        if not 0 <= row < len(drawn):
            return 0
        line = drawn[row, max(int(middle - wide), 0) : int(middle + wide) + 1]
        at = min(middle, int(wide))
        if at >= len(line) or not line[at]:
            return 0
        left, right = np.flatnonzero(~line[: at + 1]), np.flatnonzero(~line[at:])
        return (at + right[0] if len(right) else len(line)) - (left[-1] + 1 if len(left) else 0)

    start = int(round(end))
    before, rows, same = width(start - 1), 0, 0
    while rows < most:
        now = width(start + rows + 1)
        if now < max(3.0, 0.04 * wide) or now < 0.6 * before or now > 1.1 * before + 2:
            break
        same = same + 1 if now >= before and now < 0.3 * wide else 0
        if same > 5:  # that is an arrow, not a tip
            return rows - same + 1
        before, rows = now, rows + 1
    return rows


def _without_heads(boxes: list[Box]) -> list[Box]:
    """The boxes without hollow arrowheads: small ones that touch a much larger one."""
    kept = []
    for box in boxes:
        near, side = _around(box, _TOUCH), min(box[2:])
        if not any(side < _HEAD * min(b[2:]) and _shared(near, b) > 0.0 for b in boxes):
            kept.append(box)
    return kept


def _around(box: Box, rim: float) -> Box:
    x, y, w, h = box
    return (x - rim, y - rim, w + 2 * rim, h + 2 * rim)


def _agreed(gray: np.ndarray, likely: list[Box], outlined: list[Box]) -> list[Box]:
    """The nodes the model sees, where the rules put them.

    On a chart with even outlines the two agree on almost every node, and then the rules are
    trusted with the rest. On a clean scan of a sketch they do not, and only the model counts.
    """
    ink = fine_ink(gray)
    seen = likely
    spaces = _spaces(ink, [*likely, *outlined])
    likely = [box for box in likely if box not in spaces]
    outlined = [box for box in outlined if box not in spaces]
    if likely:
        usual = float(np.percentile([min(box[2:]) for box in [*likely, *outlined]], 75))
        likely = [
            box for box in likely if min(box[2:]) > _LETTER * usual or _is_low(ink, box, usual)
        ]
    # The model does not look for very large boxes, but it knows one when it sees it.
    fresh = [box for box in outlined if all(_shared(box, other) < 0.2 for other in likely)]
    sure = [s > _CERTAIN for s in node_scores(gray, fresh)]
    likely = [*likely, *(box for box, yes in zip(fresh, sure, strict=True) if yes)]
    placed, alone = [], []
    for box in likely:
        same = max(outlined, key=lambda other: _overlap(box, other), default=box)
        if same is not box and _overlap(box, same) > _TWINS:
            placed.append(same)
        else:
            alone.append(box)
    missed = [box for box in outlined if all(_shared(box, other) < 0.2 for other in placed)]
    side = float(np.median([min(box[2:]) for box in placed or [(0, 0, 0, 0)]]))
    missed = [box for box in missed if min(box[2:]) > _SPECK * side]  # not an arrowhead
    if len(placed) < _MOST * len(likely) and len(likely) > len(placed) + 1:
        return likely
    # Many outlines that the model does not see are doubtful, on a clean scan of a sketch too.
    agree = len(missed) < 2 or len(placed) >= _MOST * (len(placed) + len(missed))
    if agree and missed:
        # Small circles are often doubted, and boxes with a single letter. A box with words in it
        # that is as large as the others is one of them.
        sizes = [box[2:] for box in placed]
        placed += [
            box
            for box in missed
            if (_is_round(ink, box) or _is_alike(box[2:], sizes) and _is_free(box, alone))
            and _has_text(ink, box)
        ]
    for boxes, least in ((alone, _LIKELY), (missed, _RULED_OUT if agree else _DOUBTED)):
        for box, score in zip(boxes, node_scores(gray, boxes), strict=True):
            if score > least and all(_shared(box, other) < 0.2 for other in placed):
                placed.append(box)
    return [*placed, *_at_borders(gray, ink, placed, [*outlined, *seen])]


def _at_borders(
    gray: np.ndarray, ink: np.ndarray, placed: list[Box], others: list[Box]
) -> list[Box]:
    """Steps left out for a small circle on their border, such as a time limit, or the circle."""
    found: list[Box] = []
    for box in others:
        guests = [other for other in placed if _shared(box, other) >= 0.2]
        if not guests or any(_shared(box, other) >= 0.2 for other in found):
            continue
        is_host = all(_is_on_border(other, box) and _is_round(ink, other) for other in guests)
        if is_host or all(_is_on_border(box, other) for other in guests) and _is_round(ink, box):
            found.append(box)
    scores = node_scores(gray, found)
    return [box for box, score in zip(found, scores, strict=True) if score > _LIKELY]


def _is_on_border(small: Box, box: Box) -> bool:
    """True if the middle of a much smaller box lies on a side of the other one."""
    if small[2] * small[3] > 0.25 * box[2] * box[3]:
        return False
    x, y = small[0] + small[2] / 2 - box[0], small[1] + small[3] / 2 - box[1]
    near = 0.3 * min(small[2:])
    return min(abs(x), abs(y), abs(box[2] - x), abs(box[3] - y)) < near


def _is_low(ink: np.ndarray, box: Box, usual: float) -> bool:
    """True for a box with one line of words, in a chart where diamonds make most nodes high."""
    _, _, w, h = box
    return 0.12 * usual < h < 0.6 * w and _has_text(ink, box)


def _spaces(ink: np.ndarray, boxes: list[Box]) -> list[Box]:
    """
    Boxes that are the space between two branches that part and meet again.

    Such a space is large, and reaches into the boxes on its left and on its right. If one of
    these was not found because of it, it is still empty and much larger than any box.
    """
    found = []
    usual = float(np.median([w * h for _, _, w, h in boxes] or [0.0]))
    for box in boxes:
        x, y, w, h = box
        cut = [
            other
            for other in boxes
            if 0.02 < _shared(box, other) < 0.75 and other[2] * other[3] < 0.7 * w * h
        ]
        left = any(b[0] < x - 0.2 * b[2] and b[0] + b[2] < x + 0.5 * w for b in cut)
        right = any(b[0] + b[2] > x + w + 0.2 * b[2] and b[0] > x + 0.5 * w for b in cut)
        is_huge = bool(cut) and w * h > 3 * usual and not _has_text(ink, box)
        if left and right or is_huge:
            found.append(box)
    return found


def _outlined(gray: np.ndarray) -> list[Box]:
    """Nodes with an even outline, found by rules."""
    gray = on_blank_paper(gray)
    side = _typical_side(gray, binarize)
    if side is None:
        return []
    found = [box for wanted in _NODE_SIDES for box in _read(gray, wanted / side)]
    ink = fine_ink(gray)
    # Gaps go first, or a gap could stand in for a node that lies inside it.
    boxes = _merge(_drop_gaps(gray, ink, found))
    for box in _merge(list(_read(gray, _SMALL_SIDE / side))):
        small = 0.28 * side < max(box[2:]) < 0.75 * side and _is_round(ink, box)
        if small and all(_shared(box, other) == 0.0 for other in boxes):
            boxes.append(box)
    return boxes


def _to_outer_edge(ink: np.ndarray, box: Box) -> Box:
    """Boxes are found from the inside. Move the sides of solid shapes out to where they end."""
    x, y, w, h = box
    sides = [x, y, x + w, y + h]
    for i in range(4):
        across = i % 2 == 0  # left and right, else top and bottom
        low, high = (y + 0.2 * h, y + 0.8 * h) if across else (x + 0.2 * w, x + 0.8 * w)
        along = np.linspace(low, high, 24)
        step = -1.0 if i < 2 else 1.0
        for _ in range(_MAX_RIM):
            fixed = np.full(24, sides[i] + step)
            points = np.stack([fixed, along] if across else [along, fixed], axis=1)
            if _inked(ink, points).mean() < 0.8:
                break
            sides[i] += step
    return (sides[0], sides[1], sides[2] - sides[0], sides[3] - sides[1])


def _to_tips(ink: np.ndarray, box: Box) -> Box:
    """Move the sides of a box out to where the two lines that cross each of them meet."""
    x, y, w, h = box
    left = _tip(ink.T[::-1], len(ink.T) - 1 - x, y, h, _TIP * w)
    right = _tip(ink.T, x + w, y, h, _TIP * w)
    up = _tip(ink[::-1], len(ink) - 1 - y, x, w, _TIP * h)
    down = _tip(ink, y + h, x, w, _TIP * h)
    return (x - left, y - up, w + left + right, h + up + down)


def _tip(ink: np.ndarray, end: float, start: float, long: float, most: float) -> int:
    """How many rows below `end` the two sides of a diamond meet, or 0 if there is no such tip."""
    first, last = max(int(start + 0.25 * long), 0), int(start + 0.75 * long) + 1
    gap = None
    for step in range(int(most) + 1):
        row = int(round(end)) + step
        if row >= len(ink):
            return 0
        inked = np.flatnonzero(ink[row, first:last])
        breaks = np.flatnonzero(np.diff(inked) > 1)
        if len(breaks) == 0:
            return step if gap is not None and gap < 8 and len(inked) else 0
        now = int(inked[breaks[0] + 1] - inked[breaks[0]])
        off = (inked[breaks[0]] + inked[breaks[0] + 1]) / 2 + first - (start + long / 2)
        if len(breaks) > 1 or gap is not None and now > gap or abs(off) > 0.06 * long + 2:
            return 0
        gap = now
    return 0


def _dots(gray: np.ndarray, scale: float) -> Iterator[Box]:
    """Solid round marks, the start of a state diagram. Arrowheads are smaller or not round."""
    scale = min(scale, _MAX_SIDE / max(gray.shape), 4.0)
    smooth = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=smooth)
    dark = (small < 110).astype(np.uint8)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(dark, cv2.MORPH_OPEN, disc)
    )
    for x, y, w, h, area in stats[1:count]:
        if max(w, h) <= 1.2 * min(w, h) and max(w, h) <= 48 and 0.7 < area / (w * h) < 0.88:
            if is_disc(dark, x + (w - 1) / 2, y + (h - 1) / 2, max(w, h) / 2):
                yield tuple(float(v) / scale for v in (x, y, w, h))


def _typical_side(gray: np.ndarray, ink) -> float | None:
    """Short side of a typical node: of the size at which found boxes cover most of the picture.

    When the picture is too large or too small, only letters or a few of the boxes are found.
    """
    best, covered = None, 0.0
    for long_side in _FIRST_LOOK:
        found = _look(gray, long_side / max(gray.shape), ink)
        found = [box for box in found if box[2] * box[3] < 0.3 * gray.size]
        area = sum(box[2] * box[3] for box in found)
        if area > 1.1 * covered:
            best = float(np.median([min(box[2], box[3]) for box in found]))
            covered = area
    return best


def _read(gray: np.ndarray, scale: float) -> Iterator[Box]:
    for ink in (binarize, _fine):
        yield from _look(gray, scale, ink)


def _fine(gray: np.ndarray) -> np.ndarray:
    return fine_ink(gray).astype(np.uint8) * 255


def _look(gray: np.ndarray, scale: float, ink) -> list[Box]:
    scale = min(scale, _MAX_SIDE / max(gray.shape), 4.0)
    if abs(scale - 1.0) < 0.05:
        scale = 1.0
    else:
        smooth = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=smooth)
    return [tuple(v / scale for v in node.bbox) for node in detect_rectangles(ink(gray))]


def _shared(a: Box, b: Box) -> float:
    """Shared area as a fraction of the smaller box."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(w, 0.0) * max(h, 0.0) / max(min(a[2] * a[3], b[2] * b[3]), 1e-9)


def _overlap(a: Box, b: Box) -> float:
    """Intersection over union."""
    shared = _shared(a, b) * min(a[2] * a[3], b[2] * b[3])
    return shared / max(a[2] * a[3] + b[2] * b[3] - shared, 1e-9)


def _merge(boxes: list[Box]) -> list[Box]:
    """One box per node: the one most readings agree on."""

    def agree(a: Box, b: Box) -> bool:
        return max(abs(p - q) for p, q in zip(a, b, strict=True)) <= 0.12 * min(a[2], a[3]) + 2

    votes = [sum(agree(a, b) for b in boxes) for a in boxes]
    order = sorted(range(len(boxes)), key=lambda i: (-votes[i], -boxes[i][2] * boxes[i][3]))
    kept: list[Box] = []
    for i in order:
        if all(_shared(boxes[i], other) < _SAME for other in kept):
            twins = [b for b in boxes if agree(boxes[i], b)]
            kept.append(tuple(float(v) for v in np.median(np.array(twins), axis=0)))
    return kept


def _drop_gaps(gray: np.ndarray, ink: np.ndarray, boxes: list[Box]) -> list[Box]:
    """Remove spaces between connectors, in diagrams where nodes have text in them."""
    written = [_has_text(ink, box) for box in boxes]
    if sum(written) < 0.4 * len(boxes) and sum(written) < 4:
        return boxes
    empty = [box for box, text in zip(boxes, written, strict=True) if not text]
    sure = [box for box, s in zip(empty, node_scores(gray, empty), strict=True) if s > _SURE]
    # Small circles, for a start or an end, are often left empty, and so are diamonds.
    return [
        box
        for box, text in zip(boxes, written, strict=True)
        if text or box in sure or _is_round(ink, box) or _is_crossed_rectangle(ink, box)
    ]


def _is_crossed_rectangle(ink: np.ndarray, box: Box) -> bool:
    """True for a full rectangle with an arrow drawn over what is in it."""
    x, y, w, h = box
    solid = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    along = np.linspace(0.04, 0.96, 30)
    for a, b in ((0, None), (1, None), (None, 0), (None, 1)):
        xs = x + w * (along if a is None else np.full(30, a))
        ys = y + h * (along if b is None else np.full(30, b))
        if _inked(solid, np.stack([xs, ys], axis=1)).mean() < 0.9:
            return False
    middle = ink[int(y + 0.35 * h) : int(y + 0.65 * h) + 1, int(x + 0.35 * w) : int(x + 0.65 * w)]
    return middle.size > 0 and bool(middle.any())


def _has_text(ink: np.ndarray, box: Box) -> bool:
    """True if something is drawn inside the box that does not run on to its border."""
    x, y, w, h = (int(round(v)) for v in box)
    window = ink[max(y, 0) : y + h + 1, max(x, 0) : x + w + 1].astype(np.uint8)
    if window.size == 0:
        return False
    count, _, stats, middles = cv2.connectedComponentsWithStats(window, connectivity=8)
    height, width = window.shape
    edge = 0.08 * min(height, width)
    for i in range(1, count):
        left, top, wide, high, _area = stats[i]
        free = min(left, top, width - left - wide, height - top - high) > edge
        central = (
            abs(middles[i][0] / width - 0.5) < 0.35 and abs(middles[i][1] / height - 0.5) < 0.3
        )
        if (
            free
            and central
            and min(wide, high) >= 3
            and max(wide, high) >= 0.05 * min(height, width)
        ):
            return True
    return False


def _is_free(box: Box, others: list[Box]) -> bool:
    return all(_shared(box, other) < 0.2 for other in others)


def _is_alike(size: tuple[float, float], others: list[tuple[float, float]]) -> bool:
    """True if at least half of the others are as wide and as high."""
    same = [max(abs(size[k] - other[k]) / size[k] for k in (0, 1)) < _ALIKE for other in others]
    return len(same) > 1 and 2 * sum(same) >= len(same)


def _is_round(ink: np.ndarray, box: Box) -> bool:
    """True for a circle: as wide as high, drawn on all four sides, and blank in the corners."""
    x, y, w, h = box
    if max(w, h) > 1.25 * min(w, h):
        return False
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    around = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    middle, half = np.array([x + w / 2, y + h / 2]), np.array([w, h]) / 2
    solid = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    on_circle = _inked(solid, middle + around * half)
    diagonal = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * 0.92
    in_corners = _inked(ink, middle + diagonal * half)
    return on_circle.mean() > 0.85 and in_corners.sum() <= 1


def _inked(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    xs = np.clip(np.rint(points[:, 0]).astype(int), 0, mask.shape[1] - 1)
    ys = np.clip(np.rint(points[:, 1]).astype(int), 0, mask.shape[0] - 1)
    return mask[ys, xs]
