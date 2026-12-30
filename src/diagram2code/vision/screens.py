# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Screenshots: what belongs to the drawing program, and pages with a dark chart on them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import cv2
import numpy as np

from .preprocess import page_color

Box = tuple[float, float, float, float]

_MAIN = 4  # steps of a chart, at least, where buttons around it are looked for
_FEW = 3  # buttons that a wrong arrow may join, at most
_AT_EDGE = 0.12  # part of the picture between a button and the edge, at most
_APART = 100  # levels between a light page and a dark panel, at least
_HALF = 0.4  # part of the picture that the panel covers, at least
_RIM = 4  # px, border of a panel


def find_buttons(
    boxes: Mapping[int, Box], edges: Iterable[tuple[int, int]], size: tuple[int, int]
) -> set[int]:
    """
    Boxes that are buttons and tabs of a drawing program, around the chart in a screenshot.

    They lie outside the chart, in a row or a column along one edge of the picture, and there are
    more of them along another edge.
    """
    groups = {i: {i} for i in boxes}
    for a, b in edges:
        if a in groups and b in groups and groups[a] is not groups[b]:
            groups[a] |= groups[b]
            for i in groups[b]:
                groups[i] = groups[a]
    main = max(groups.values(), key=len, default=set())
    if len(main) < _MAIN:
        return set()
    corners = np.array([[x, y, x + w, y + h] for x, y, w, h in (boxes[i] for i in main)])
    left, top, right, bottom = *corners[:, :2].min(axis=0), *corners[:, 2:].max(axis=0)
    out = {
        i
        for i, (x, y, w, h) in boxes.items()
        if len(groups[i]) <= _FEW and (x + w < left or x > right or y + h < top or y > bottom)
    }
    height, width = size
    sides: list[list[float]] = [[], [], [], []]  # middles along the top, bottom, left and right
    for i in out:
        x, y, w, h = boxes[i]
        # Each counts for the nearest edge alone, or the ends of a last row of steps count twice.
        away = [y / height, 1 - (y + h) / height, x / width, 1 - (x + w) / width]
        side = int(np.argmin(away))
        if away[side] < _AT_EDGE:
            sides[side].append(y + h / 2 if side < 2 else x + w / 2)
    in_line = [sum(abs(a - b) < 8 for b in side) > 1 for side in sides for a in side]
    used = sum(bool(side) for side in sides)
    return out if used > 1 and sum(in_line) > 1 and len(out) > 3 else set()


def fill_margin(bgr: np.ndarray) -> np.ndarray:
    """
    `bgr` with the page around a dark panel in the colour of the panel, or `bgr` itself.

    A chart in dark colours is often shown on a white page. The strokes on the panel are light
    then, but the page around it is too. The same goes for a light panel on a dark page.
    """
    page = page_color(bgr).astype(np.int16)
    other = (np.abs(bgr.astype(np.int16) - page).max(axis=2) > _APART).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(other, connectivity=4)
    if count < 2:
        return bgr
    x, y, w, h, _ = stats[1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())].tolist()
    height, width = other.shape
    if w * h < _HALF * width * height or w * h > 0.98 * width * height:
        return bgr
    inside = np.s_[y + _RIM : y + h - _RIM, x + _RIM : x + w - _RIM]
    panel = bgr[inside]
    color = np.median(panel.reshape(-1, 3), axis=0)
    flat = np.abs(panel.astype(np.int16) - color).max(axis=2) < 16
    rim = [flat[0], flat[-1], flat[:, 0], flat[:, -1]]
    if flat.mean() < _HALF or min(float(side.mean()) for side in rim) < 0.8:
        return bgr
    if abs(float(color.mean()) - float(page.mean())) < _APART:
        return bgr
    filled = np.empty_like(bgr)
    filled[:] = color.astype(np.uint8)
    filled[inside] = panel
    return filled
