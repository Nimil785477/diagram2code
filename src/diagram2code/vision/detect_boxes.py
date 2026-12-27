# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Find node outlines even when arrows touch, enter or cross them.

Two complementary searches on a binary image (white strokes on black):

- Rectangles from their border lines. Lines inside or outside the box do not matter.
- Closed convex outlines (ovals, rounded boxes, diamonds) from the empty area they enclose,
  including diamonds that arrows cut into pieces.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

Box = tuple[int, int, int, int]

_MIN_SIDE = 18
_MIN_HOLE_AREA = 300
_CORNER_TOLERANCE = 5
_MAX_OVERSHOOT = 14
_MIN_SOLIDITY = 0.87  # the curved lid of a cylinder dents its body
_MIN_OUTLINE_INK = 0.9
_MAX_ASPECT = 12.0
_MAX_SEGMENTS = 160  # longest strokes along one axis. Only cluttered photos have more
_MAX_HOLES = 250


@dataclass(frozen=True)
class _Segment:
    start: int
    end: int
    at: int  # centre of the stroke across its length
    low: int
    high: int


@dataclass(frozen=True)
class _Hole:
    box: Box
    area: int
    solidity: float
    mask: np.ndarray  # full-image mask


def _segments(binary: np.ndarray, horizontal: bool) -> list[_Segment]:
    """Long straight strokes along one axis."""
    kernel = np.ones((1, _MIN_SIDE - 3) if horizontal else (_MIN_SIDE - 3, 1), np.uint8)
    strokes = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    out = []
    for x, y, w, h, _area in stats[1:count]:
        if not horizontal:
            x, y, w, h = y, x, h, w
        if h <= 12 and w >= _MIN_SIDE - 3:
            out.append(_Segment(int(x), int(x + w), int(y + h // 2), int(y), int(y + h)))
    return sorted(out, key=lambda s: s.start - s.end)[:_MAX_SEGMENTS]


def _border_ink(binary: np.ndarray, points: np.ndarray) -> float:
    """Fraction of outline points with a stroke within two pixels."""
    height, width = binary.shape
    xs = np.clip(np.rint(points[:, 0]).astype(int), 0, width - 1)
    ys = np.clip(np.rint(points[:, 1]).astype(int), 0, height - 1)
    return float((binary[ys, xs] > 0).mean())


def _between(top: _Segment, bottom: _Segment, left: _Segment, right: _Segment) -> Box:
    """Box along the middle of its border strokes."""
    return (left.at, top.at, right.at - left.at, bottom.at - top.at)


def _side(segment: _Segment, start: int, end: int) -> int | None:
    """How far a stroke overshoots a box side, or None if it does not cover the side."""
    before, after = start - segment.start, segment.end - end
    if min(before, after) < -_CORNER_TOLERANCE:
        return None
    return max(before, after, 0)


def _rectangles(binary: np.ndarray) -> list[Box]:
    """
    Rectangles with a stroke along all four sides.

    An arrow that crosses near a corner makes a side look slightly too long, and a connector may
    run on from one side. Loops made of connectors overshoot on several sides.
    """
    rows = sorted(_segments(binary, horizontal=True), key=lambda s: s.at)
    cols = sorted(_segments(binary, horizontal=False), key=lambda s: s.at)
    scored: list[tuple[int, int, Box]] = []

    for i, top in enumerate(rows):
        for bottom in rows[i + 1 :]:
            y0, y1 = top.low, bottom.high
            if y1 - y0 < _MIN_SIDE:
                continue
            x_low = max(top.start, bottom.start) - _CORNER_TOLERANCE
            x_high = min(top.end, bottom.end) + _CORNER_TOLERANCE
            posts = [
                (col, over)
                for col in cols
                if col.low >= x_low
                and col.high <= x_high
                and (over := _side(col, y0, y1)) is not None
            ]
            for (left, over_l), (right, over_r) in combinations(posts, 2):
                x0, x1 = left.low, right.high
                over_t, over_b = _side(top, x0, x1), _side(bottom, x0, x1)
                if x1 - x0 < _MIN_SIDE or over_t is None or over_b is None:
                    continue
                overshoot = (over_l, over_r, over_t, over_b)
                long_sides = sum(o > _MAX_OVERSHOOT for o in overshoot)
                if long_sides <= 1:
                    scored.append((long_sides, sum(overshoot), _between(top, bottom, left, right)))
    return [box for _, _, box in sorted(scored)]


def _holes(binary: np.ndarray, min_area: int) -> list[_Hole]:
    """Empty areas fully enclosed by strokes."""
    empty = (binary == 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(empty, connectivity=4)
    height, width = binary.shape
    out = []
    for label in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < min_area or x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        window = (labels[y : y + h, x : x + w] == label).astype(np.uint8)
        contours, _ = cv2.findContours(window, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outline = max(contours, key=cv2.contourArea)
        filled = np.zeros_like(window)  # text inside a node does not dent its outline
        cv2.drawContours(filled, [outline], -1, 1, thickness=-1)
        hull = np.zeros_like(window)
        cv2.fillConvexPoly(hull, cv2.convexHull(outline), 1)
        mask = np.zeros(binary.shape, np.uint8)
        mask[y : y + h, x : x + w] = filled
        out.append(_Hole((x, y, w, h), area, float(filled.sum() / hull.sum()), mask))
    return out


def _diamond_points(box: Box) -> np.ndarray:
    x, y, w, h = box
    corners = np.array(
        [(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2)], dtype=float
    )
    t = np.linspace(0.0, 1.0, 40, endpoint=False)[:, None]
    sides = [a + t * (b - a) for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True)]
    return np.concatenate(sides)


def _area(box: Box) -> int:
    return box[2] * box[3]


def _overlap(a: Box, b: Box) -> float:
    """Shared area as a fraction of the smaller box."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(min(a[2] * a[3], b[2] * b[3]), 1)


def _plausible(box: Box) -> bool:
    _, _, w, h = box
    return min(w, h) >= _MIN_SIDE and max(w, h) / min(w, h) <= _MAX_ASPECT


def _cut_diamonds(binary: np.ndarray, holes: list[_Hole], stroke: int) -> list[Box]:
    """Diamonds that arrows running to the centre have split into pieces."""
    thick = cv2.dilate(binary, np.ones((3, 3), np.uint8))
    grow = np.ones((2 * stroke + 3, 2 * stroke + 3), np.uint8)
    grown = [cv2.dilate(hole.mask, grow) for hole in holes]
    near = {
        (i, j)
        for i, j in combinations(range(len(holes)), 2)
        if np.count_nonzero(grown[i] & holes[j].mask) > 0
    }
    found = []
    for size in (1, 2, 3, 4):
        for group in combinations(range(len(holes)), size):
            linked = sum((i, j) in near for i, j in combinations(group, 2))
            if linked < size - 1:
                continue
            boxes = np.array([holes[i].box for i in group])
            x0, y0 = boxes[:, 0].min(), boxes[:, 1].min()
            x1 = (boxes[:, 0] + boxes[:, 2]).max()
            y1 = (boxes[:, 1] + boxes[:, 3]).max()
            box = (int(x0) - 1, int(y0) - 1, int(x1 - x0) + 1, int(y1 - y0) + 1)
            filled = sum(holes[i].area for i in group) / (box[2] * box[3])
            if not _plausible(box) or not 0.35 <= filled <= 0.56:
                continue
            if _border_ink(thick, _diamond_points(box)) >= _MIN_OUTLINE_INK:
                found.append(box)
    return found


def _grow(box: Box, by: int, shape: tuple[int, int]) -> Box:
    x, y, w, h = box
    x0, y0 = max(x - by, 0), max(y - by, 0)
    return (x0, y0, min(x + w + by, shape[1]) - x0, min(y + h + by, shape[0]) - y0)


def _stroke_width(binary: np.ndarray) -> int:
    distance = cv2.distanceTransform((binary > 0).astype(np.uint8), cv2.DIST_L2, 3)
    ridge = distance[(distance > 0) & (distance >= cv2.dilate(distance, np.ones((3, 3))))]
    return int(np.clip(round(2 * float(np.median(ridge))), 1, 12)) if ridge.size else 2


def _with_lid(body: Box, holes: list[_Hole], stroke: int) -> Box:
    """The body of a cylinder together with the oval on top of it."""
    x, y, w, h = body
    for hole in holes:
        lx, ly, lw, lh = hole.box
        level = max(abs(lx - x), abs(lx + lw - x - w)) <= stroke + 3
        if level and ly < y and lh < 0.6 * h and y - stroke - 3 <= ly + lh <= y + 0.5 * h:
            return (min(x, lx), ly, max(w, lw), y + h - ly)
    return body


def _rim(hole: _Hole) -> np.ndarray:
    """(x, y) of the pixels along the edge of a hole."""
    x, y, w, h = hole.box
    x0, y0 = max(x - 1, 0), max(y - 1, 0)
    window = hole.mask[y0 : y + h + 1, x0 : x + w + 1]
    rim = cv2.morphologyEx(window, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(rim)
    return np.stack([xs + x0, ys + y0], axis=1)


def _shares_border(rim: np.ndarray, box: Box, reach: int) -> bool:
    """True if a good part of the rim of a hole runs along the outside of a box."""
    x, y, w, h = box
    low, high = (x - reach, y - reach), (x + w + reach, y + h + reach)
    inside = np.all((rim >= low) & (rim < high), axis=1)
    return len(rim) > 0 and float(inside.mean()) > 0.08


def find_node_boxes(binary: np.ndarray) -> list[Box]:
    """Bounding boxes of node outlines."""
    binary = (binary > 0).astype(np.uint8) * 255
    kept: list[Box] = []
    stroke = _stroke_width(binary)

    clean = [box for box in _rectangles(binary) if _plausible(box)]
    for box in clean:
        # A frame drawn around several nodes is not itself a node.
        inside = [o for o in clean if o != box and _overlap(o, box) > 0.9 and _area(o) < _area(box)]
        if any(_overlap(a, b) < 0.3 for a, b in combinations(inside, 2)):
            continue
        if all(_overlap(box, other) < 0.3 for other in kept):
            kept.append(box)

    holes = _holes(binary, 60)
    free = [h for h in holes if all(_overlap(h.box, k) < 0.6 for k in kept)]
    pieces = sorted(free, key=lambda h: h.area)[:24]
    for box in _cut_diamonds(binary, pieces, stroke):
        box = _grow(box, stroke // 2, binary.shape)
        if all(_overlap(box, other) < 0.3 for other in kept):
            kept.append(box)

    whole = [h for h in free if h.area >= _MIN_HOLE_AREA and h.solidity >= _MIN_SOLIDITY]
    whole = sorted(whole, key=lambda h: -h.area)[:_MAX_HOLES]
    full = {id(hole): _with_lid(hole.box, holes, stroke) for hole in whole}
    for hole in sorted(whole, key=lambda h: (full[id(h)] == h.box, h.area)):  # cylinders first
        box = _grow(full[id(hole)], stroke // 2, binary.shape)
        if not _plausible(box) or any(_overlap(box, other) >= 0.3 for other in kept):
            continue
        # The space between connectors is bounded by the nodes around it. A node is not.
        rim, reach = _rim(hole), stroke + 3
        beside = [k for k in kept if _overlap(_grow(k, reach, binary.shape), hole.box) > 0]
        if any(_shares_border(rim, other, reach) for other in beside):
            continue
        kept.append(box)
    return kept
