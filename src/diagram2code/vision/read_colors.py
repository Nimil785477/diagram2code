# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Read the colours a chart is drawn in, as `#rrggbb`.

A colour is left out where the drawing uses the ordinary one: white paper, black lines and text.
"""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from diagram2code.vision.preprocess import is_paper

Box = tuple[int, int, int, int]
Look = dict[str, str]  # any of fill, stroke, text

_FILL = 9  # how far a fill must be from the page, of 255
_FILL_ON_PAPER = 45  # the same on a photo, where light and shadow colour the page
_LINE = 30  # how far a line must be from what is around it
_BLACK = (100, 20)  # brightest channel, and difference between channels, of a plain black line
_BLACK_ON_PAPER = (256, 45)  # on a photo any grey is a black or a pencil line in some light
_ALIKE = 5  # colours this close are the same one
_ALIKE_ON_PAPER = 40  # the same on a photo


def read_colors(bgr: np.ndarray, boxes: list[Box]) -> tuple[Look, list[Look]]:
    """(page colour as `page` if it is not white, colours of every box)."""
    paper = is_paper(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if paper:
        bgr = _evenly_lit(bgr)
    page = np.array([255, 255, 255]) if paper else _common(bgr.reshape(-1, 3)[::7])
    found = [_box_colors(bgr, box, page, _FILL_ON_PAPER if paper else _FILL) for box in boxes]
    found = _tidy(found, _ALIKE_ON_PAPER if paper else _ALIKE)
    is_dark = page.max() < 110
    looks = []
    for colors in found:
        look = {key: _hex(value) for key, value in colors.items()}
        for key in ("stroke", "text"):
            if key in colors and not is_dark and _is_black(colors[key], paper):
                del look[key]
        looks.append(look)
    return ({} if page.min() > 243 else {"page": _hex(page)}), looks


def line_colors(bgr: np.ndarray, lines: list[np.ndarray]) -> list[str | None]:
    """Colour of drawn lines, given points along each. None for black, or if it cannot be told."""
    paper = is_paper(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if paper:
        bgr = _evenly_lit(bgr)
    page = _common(bgr.reshape(-1, 3)[::7])
    found = [{"line": c} if c is not None else {} for c in (_one(bgr, p, page) for p in lines)]
    colors = [item.get("line") for item in _tidy(found, _ALIKE_ON_PAPER if paper else _ALIKE)]
    return [
        None if color is None or _is_black(color, paper) and page.min() > 110 else _hex(color)
        for color in colors
    ]


def _one(bgr: np.ndarray, points: np.ndarray, page: np.ndarray) -> np.ndarray | None:
    height, width = bgr.shape[:2]
    seen = []
    for x, y in np.rint(points).astype(int):
        window = bgr[max(y - 2, 0) : min(y + 3, height), max(x - 2, 0) : min(x + 3, width)]
        if window.size:
            pixels = window.reshape(-1, 3).astype(int)
            away = np.abs(pixels - page).max(axis=1)
            if away.max() > _LINE:
                seen.append(pixels[away.argmax()])
    return np.median(np.array(seen), axis=0).astype(int) if len(seen) >= 3 else None


def _evenly_lit(bgr: np.ndarray) -> np.ndarray:
    """A photo as if the light were white and the same everywhere."""
    height, width = bgr.shape[:2]
    small = cv2.resize(bgr, (96, max(int(96 * height / width), 8)), interpolation=cv2.INTER_AREA)
    # The page is the brightest thing around, except where a shape is filled.
    light = cv2.dilate(small, np.ones((9, 9), np.uint8))
    light = cv2.GaussianBlur(light, (0, 0), 6)
    light = cv2.resize(light, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(bgr, np.maximum(light, 1), scale=245)


def _common(pixels: np.ndarray) -> np.ndarray:
    """The most frequent colour, not mixed with others."""
    pixels = pixels.astype(int)
    steps = pixels // 12
    keys = steps[:, 0] * 4096 + steps[:, 1] * 64 + steps[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    return np.median(pixels[keys == values[counts.argmax()]], axis=0).astype(int)


def _box_colors(bgr: np.ndarray, box: Box, page: np.ndarray, least: int) -> dict[str, np.ndarray]:
    x, y, w, h = box
    height, width = bgr.shape[:2]
    inside = bgr[
        max(y + h // 5, 0) : min(y + h - h // 5, height),
        max(x + w // 5, 0) : min(x + w - w // 5, width),
    ].reshape(-1, 3)
    if len(inside) < 12:
        return {}
    found = {}
    fill = _common(inside)
    if np.abs(fill - page).max() > least:
        found["fill"] = fill
    else:
        fill = page
    away = np.abs(inside.astype(int) - fill).max(axis=1)
    if away.max() > 2 * _LINE and (away > 0.5 * away.max()).mean() > 0.004:
        found["text"] = np.median(inside[away > 0.75 * away.max()], axis=0).astype(int)
    stroke = _outline_color(bgr, box, page, fill)
    if stroke is not None:
        found["stroke"] = stroke
    return found


def _outline_color(bgr: np.ndarray, box: Box, page, fill) -> np.ndarray | None:
    """Look from outside towards the middle of all four sides: the first line met is the outline."""
    x, y, w, h = box
    height, width = bgr.shape[:2]
    reach = max(6, int(0.12 * min(w, h)))
    rays = []
    for part in (0.42, 0.46, 0.5, 0.54, 0.58):
        row, column = int(y + part * h), int(x + part * w)
        if 0 <= row < height:
            rays += [bgr[row, max(x - 5, 0) : x + reach], bgr[row, x + w - reach : x + w + 5][::-1]]
        if 0 <= column < width:
            rays += [
                bgr[max(y - 5, 0) : y + reach, column],
                bgr[y + h - reach : y + h + 5, column][::-1],
            ]
    seen = []
    for ray in rays:
        if len(ray) < 4:
            continue
        ray = ray.astype(int)
        from_page = np.abs(ray - page).max(axis=1)
        from_fill = np.abs(ray - fill).max(axis=1)
        met = np.flatnonzero(from_page > _LINE)
        if len(met):
            part = slice(met[0], met[0] + 6)
            both = np.minimum(from_page[part], from_fill[part])
            if both.max() > _LINE:
                seen.append(ray[met[0] + both.argmax()])
    if len(seen) >= 4:
        return np.median(np.array(seen), axis=0).astype(int)
    return fill if np.abs(fill - page).max() > _FILL else None  # filled, without an outline


def _tidy(found: list[dict[str, np.ndarray]], alike: int) -> list[dict[str, np.ndarray]]:
    """Give colours that are nearly the same one value, the most frequent."""
    for key in {key for colors in found for key in colors}:
        kept: list[np.ndarray] = []
        values = Counter(tuple(int(v) for v in colors[key]) for colors in found if key in colors)
        for value, _ in values.most_common():
            if all(np.abs(np.array(value) - other).max() > alike for other in kept):
                kept.append(np.array(value))
        for colors in found:
            if key in colors:
                near = min(kept, key=lambda other: np.abs(colors[key] - other).max())
                colors[key] = near
    return found


def _is_black(color: np.ndarray, paper: bool) -> bool:
    brightest, spread = _BLACK_ON_PAPER if paper else _BLACK
    return color.max() < brightest and color.max() - color.min() < spread


def _hex(color: np.ndarray) -> str:
    blue, green, red = (int(min(max(v, 0), 255)) for v in color)
    return f"#{red:02x}{green:02x}{blue:02x}"
