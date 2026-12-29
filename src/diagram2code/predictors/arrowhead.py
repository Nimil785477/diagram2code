# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Read whether a line ends in an arrowhead.

A small network, fitted to labelled line ends, is slid along the last stretch of a line and the
best match counts. It sees the ink around the line and nothing else.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

BEHIND = 26  # px of line the model looks at, counted from the box border outwards
AHEAD = 4  # px it looks past the border
REACH = 84  # px a line may run into the bounding box before it meets the outline
_SIDE = 9  # px either side of the line
LENGTH = BEHIND + AHEAD


@lru_cache(maxsize=2)
def _model(by_hand: bool) -> list[np.ndarray]:
    """Hidden weights, hidden bias, output weights, output bias."""
    file = "arrowhead_sketch_model.json" if by_hand else "arrowhead_model.json"
    data = json.loads(Path(__file__).with_name(file).read_text("utf-8"))
    names = ("hidden_weights", "hidden_bias", "output_weights", "output_bias")
    layers = [np.array(data[name], dtype=np.float32) for name in names]
    if layers[0].shape != (len(layers[1]), LENGTH * (_SIDE + 1)):
        raise ValueError("arrowhead model has the wrong shape")
    return [layers[0].T, *layers[1:]]


def logit(layers: list[np.ndarray], windows: np.ndarray) -> np.ndarray:
    hidden = np.maximum(windows @ layers[0] + layers[1], 0.0)
    return hidden @ layers[2] + layers[3]


def sample(ink: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Read a mask at (..., 2) xy points. Points outside the image count as blank."""
    height, width = ink.shape
    xs = np.rint(points[..., 0]).astype(int)
    ys = np.rint(points[..., 1]).astype(int)
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    out = np.zeros(xs.shape, dtype=bool)
    out[valid] = ink[ys[valid], xs[valid]]
    return out


def line_strip(ink: np.ndarray, point: np.ndarray, outward: np.ndarray) -> np.ndarray:
    """Ink along a line end, folded over the line: rows run from inside the box outwards."""
    normal = np.array([-outward[1], outward[0]])
    along = np.arange(-AHEAD - REACH, BEHIND)[:, None, None] * outward
    across = np.arange(-_SIDE, _SIDE + 1)[None, :, None] * normal
    strip = sample(ink, point + along + across).astype(np.float32)
    return (strip[:, _SIDE:] + strip[:, _SIDE::-1]) / 2.0


def depth_inside(box: tuple[float, float, float, float], point: np.ndarray) -> int:
    """How far past `point` an arrowhead may sit. Some diagrams draw arrows to the box centre."""
    x, y, w, h = box
    return min(int(math.hypot(x + w / 2 - point[0], y + h / 2 - point[1])) + 3, REACH)


def head_score(
    ink: np.ndarray,
    point: np.ndarray,
    outward: np.ndarray,
    first: int,
    last: int,
    *,
    by_hand: bool = False,
) -> float:
    """
    How much a line end looks like an arrowhead, from 0 to 1.

    `outward` points from the box along the line. The arrowhead may sit `first` to `last` px
    further in than `point`. Arrowheads drawn with a pen have a model of their own.
    """
    strip = line_strip(ink, point, outward)
    if first < 0:  # beyond the strip the line is taken to go on
        strip = np.concatenate([strip, np.repeat(strip[-1:], -first, axis=0)])
    starts = REACH - np.arange(first, min(last, REACH) + 1)
    rows = starts[:, None] + np.arange(LENGTH)[None, :]
    best = float(logit(_model(by_hand), strip[rows].reshape(len(starts), -1)).max())
    return 1.0 / (1.0 + math.exp(-max(min(best, 30.0), -30.0)))


def thick_head_score(
    ink: np.ndarray, point: np.ndarray, outward: np.ndarray, width: float, depth: float
) -> float | None:
    """
    How much the end of a thick line looks like an arrowhead, or None if no line can be seen.

    The head of a line this thick is hardly wider than the line. It counts how far the ink
    reaches on both sides of the line, over a head's length from the box.
    """
    normal = np.array([-outward[1], outward[0]])
    along = np.arange(-depth, 9.0 * width)
    half = int(4 * width)
    rows = sample(
        ink,
        point + along[:, None, None] * outward + np.arange(-half, half + 1)[None, :, None] * normal,
    )
    middle = rows[:, half - 1 : half + 2].any(axis=1)
    # How far the ink goes on without a gap, to one side and to the other.
    left = np.cumprod(rows[:, half - 1 :: -1], axis=1).sum(axis=1)
    right = np.cumprod(rows[:, half + 1 :], axis=1).sum(axis=1)
    whole = (left + right + 1) * middle
    line = np.flatnonzero((along >= 0) & middle & (whole < 3 * width))
    if len(line) < width:
        return None
    usual, width = width, float(np.median(whole[line]))
    if width < 0.8 * usual:
        return None  # a thin one next to thick ones
    line = line[np.abs(whole[line] - width) < 0.25 * width]
    shift = float(np.median((right - left)[line])) / 2.0
    # Wider than any arrowhead is the side of the box.
    outline = np.flatnonzero((whole > 1.5 * half) & (along < 1.5 * width))
    first = int(outline[-1]) + 1 if len(outline) else int(depth)
    if len(outline):  # which a line that comes in at a slant leaves bit by bit
        while first + 1 < len(whole) and whole[first] > max(whole[first + 1], 1.5 * width):
            first += 1
    # Skip what may be left of the outline, and look no further than a head is long.
    part = slice(first + int(0.35 * width), first + int(3.5 * width))
    reach = np.minimum(left[part] + shift, right[part] - shift)[whole[part] < 1.5 * half]
    if not len(reach):
        return None
    wide = float(np.sort(reach)[-max(int(0.15 * width), 1) :][0]) * 2.0 / width
    return float(np.clip((wide - 1.1) / 0.3, 0.0, 1.0))


_MIN_HOLLOW, _MAX_HOLLOW = 12, 420  # px enclosed by a hollow arrowhead
_HEAD_LENGTH, _HEAD_HALF = 11.0, 5.0


def fill_hollow_heads(ink: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> None:
    """Redraw arrowheads that are only outlined as solid ones of a usual size, in place."""
    blank = (~ink).astype(np.uint8)
    count, labels, stats, middles = cv2.connectedComponentsWithStats(blank, connectivity=4)
    for label in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[label])
        if not _MIN_HOLLOW <= area <= _MAX_HOLLOW or max(w, h) > 40:
            continue
        cx, cy = middles[label]
        if any(bx < cx < bx + bw and by < cy < by + bh for bx, by, bw, bh in boxes):
            continue
        window = (labels[y : y + h, x : x + w] == label).astype(np.uint8)
        points = cv2.findNonZero(window)
        size, corners = cv2.minEnclosingTriangle(points)
        if corners is None or area < 0.6 * size:
            continue
        corners = corners.reshape(3, 2) + (x, y)
        tip = _tip(ink, corners)
        if tip is not None:
            _redraw(ink, corners, tip)


def _tip(ink: np.ndarray, corners: np.ndarray) -> int | None:
    """Index of the corner opposite to the side where the line comes in."""
    found = []
    for i in range(3):
        a, b = corners[(i + 1) % 3], corners[(i + 2) % 3]
        base = (a + b) / 2.0
        axis = corners[i] - base
        length = float(np.hypot(*axis))
        lean = abs(float(axis @ (b - a))) / max(length * float(np.hypot(*(b - a))), 1e-9)
        if length < 4.0 or lean > 0.35:
            continue
        shaft = base - np.arange(4.0, 10.0)[:, None] * axis / length
        side = np.array([-axis[1], axis[0]]) / length
        line = np.any([sample(ink, shaft + s * side) for s in (-1.0, 0.0, 1.0)], axis=0).all()
        clear = not any(sample(ink, shaft[2:] + s * side).any() for s in (-6.0, 6.0))
        if line and clear:
            found.append(i)
    return found[0] if len(found) == 1 else None


def _redraw(ink: np.ndarray, corners: np.ndarray, tip: int) -> None:
    end = corners[tip]
    base = (corners[(tip + 1) % 3] + corners[(tip + 2) % 3]) / 2.0
    axis = (end - base) / float(np.hypot(*(end - base)))
    side = np.array([-axis[1], axis[0]])
    canvas = ink.astype(np.uint8)
    middle = corners.mean(axis=0)
    outline = middle + (corners - middle) * 1.25
    outline[tip] = end + 1.0 * axis
    cv2.fillConvexPoly(canvas, np.rint(outline).astype(np.int32), 0)
    start = base - 5.0 * axis
    cv2.line(canvas, _pixel(start), _pixel(end - 3.0 * axis), 1, 2)
    neck = end - _HEAD_LENGTH * axis
    head = np.array([end, neck + _HEAD_HALF * side, neck - _HEAD_HALF * side])
    cv2.fillConvexPoly(canvas, np.rint(head).astype(np.int32), 1)
    ink[:] = canvas > 0


def _pixel(point: np.ndarray) -> tuple[int, int]:
    return int(round(point[0])), int(round(point[1]))
