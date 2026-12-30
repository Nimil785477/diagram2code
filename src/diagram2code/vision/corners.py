# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Close the small gaps in arrows that are drawn as two lines."""

from __future__ import annotations

import cv2
import numpy as np

Box = tuple[float, float, float, float]

_LONG = 15  # px, a line whose end is looked at, at least
_LETTER = 30  # px, height of a letter, at most
_THICK = 6  # px, at most
_GAP = 10  # px between two lines that were meant to meet, at most
_NEAR = 12  # px from a box, where a line that ends there belongs to it
_JUMP = 30  # px of a line left out where another one passes, at most
_MOST_ENDS = 300  # more ends than that are not arrows


def join_corners(ink: np.ndarray, boxes: list[Box]) -> np.ndarray:
    """
    Mask of what is missing where two lines almost meet, outside the boxes.

    Arrows with a bend are often drawn as two lines, with a few pixels between them. Where a line
    is broken because another one passes, it goes on behind it, and nothing is joined.
    """
    outside = ink.astype(np.uint8)
    for x, y, w, h in boxes:
        outside[max(int(y) - 2, 0) : int(y + h) + 3, max(int(x) - 2, 0) : int(x + w) + 3] = 0
    missing = np.zeros(ink.shape, np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
    # Short lines and arrows count too, but no letters
    size = stats[:, 2:4].max(axis=1)
    is_line = size > _LETTER
    for shape in ((1, _LONG), (_LONG, 1)):
        runs = cv2.morphologyEx(outside, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
        length = np.bincount(labels[runs > 0], minlength=count)
        is_line |= length > np.where(size > 0.7 * _LETTER, 0.5, 0.9) * stats[:, 4]
    is_line &= stats[:, 4] <= _THICK * (stats[:, 2] + stats[:, 3])  # no words on a patch
    is_line[0] = False
    ends = _open_ends(outside, labels, is_line)
    if len(ends) > _MOST_ENDS:
        return missing > 0
    near = [(x - _NEAR, y - _NEAR, x + w + _NEAR, y + h + _NEAR) for x, y, w, h in boxes]
    height, width = ink.shape
    for x, y, way in ends:
        if any(a <= x <= c and b <= y <= d for a, b, c, d in near):
            continue
        if any(_goes_on((x, y, way), other) for other in ends):
            continue
        left, top = max(x - _GAP, 0), max(y - _GAP, 0)
        window = labels[top : min(y + _GAP + 1, height), left : min(x + _GAP + 1, width)]
        ys, xs = np.nonzero(is_line[window] & (window != labels[y, x]))
        if not len(xs):
            continue
        away = np.stack([xs + left - x, ys + top - y], axis=1)
        nearest = away[np.hypot(away[:, 0], away[:, 1]).argmin()]
        # Not a line that runs beside this one
        if nearest @ np.array(way) < 0:
            continue
        cv2.line(missing, (x, y), (int(x + nearest[0]), int(y + nearest[1])), 1, 2)
    return missing > 0


def _open_ends(
    outside: np.ndarray, labels: np.ndarray, is_line: np.ndarray
) -> list[tuple[int, int, tuple[int, int]]]:
    """Where horizontal and vertical lines stop, and the way they were going."""
    found = []
    for k, shape in enumerate(((1, _LONG), (_LONG, 1))):
        runs = cv2.morphologyEx(outside, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
        for x, y, w, h, _area in stats[1:].tolist():
            thick = (h, w)[k]
            if thick > _THICK:
                continue
            for way in (-1, 1):
                if k == 0:
                    end = (x if way < 0 else x + w - 1, y + h // 2)
                    ahead = np.s_[max(y - 3, 0) : y + h + 3, max(end[0] - 3, 0) : end[0] + 4]
                else:
                    end = (x + w // 2, y if way < 0 else y + h - 1)
                    ahead = np.s_[max(end[1] - 3, 0) : end[1] + 4, max(x - 3, 0) : x + w + 3]
                label = labels[end[1], end[0]]
                # At a bend, or where lines meet, there is more ink around the end.
                if is_line[label] and np.count_nonzero(outside[ahead]) <= 5 * thick:
                    found.append((*end, (way, 0) if k == 0 else (0, way)))
    return found


def _goes_on(
    end: tuple[int, int, tuple[int, int]], other: tuple[int, int, tuple[int, int]]
) -> bool:
    """True if a line that stops here goes on at the other end, behind a line that passes."""
    way, back = end[2], other[2]
    if (way[0] + back[0], way[1] + back[1]) != (0, 0):
        return False
    off = other[0] - end[0], other[1] - end[1]
    ahead = off[0] * way[0] + off[1] * way[1]
    aside = abs(off[0] * way[1]) + abs(off[1] * way[0])
    return 0 < ahead <= _JUMP and aside <= 2
