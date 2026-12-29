# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""
Pale rectangles with words that lie on arrows, as Mermaid draws them.

They are often half transparent, so that the arrow is still there under the words, only fainter.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import combinations

import cv2
import numpy as np

from diagram2code.vision.preprocess import fine_ink

Box = tuple[int, int, int, int]

_PALE = 60  # levels a patch is darker than the page, at most
_FAINT = 0.6  # of the darkness of the words. An arrow under a patch has less
_NEAR = 2  # px around a patch that are left out
_RINGS = (8, 22)  # px around it in which its arrow must show, more for one with gaps
_COVERED = 0.6  # of the way between two ends of lines, where more than two reach a patch


def overlap(a: Sequence[int], b: Sequence[int]) -> bool:
    across = min(a[0] + a[2], b[0] + b[2]) > max(a[0], b[0])
    return across and min(a[1] + a[3], b[1] + b[3]) > max(a[1], b[1])


def find_patches(gray: np.ndarray, boxes: Sequence[Box], *, anywhere: bool = False) -> list[Box]:
    """
    Such patches outside of the steps, or anywhere.

    `gray` is the picture as it is, but dark on light.
    """
    if not boxes:
        return []
    side = float(np.median([min(box[2:]) for box in boxes]))
    pale = np.bincount(gray.ravel(), minlength=256)
    pale[: max(int(pale.argmax()) - _PALE, 0)] = 0
    low = max(0.07 * side, 8.0)  # px, height of a patch with one line of words
    found: list[Box] = []
    for _ in range(10):  # the most common pale tones: page, frames, steps and patches
        tone = int(pale.argmax())
        if pale[tone] < 0.05 * side**2:
            break
        pale[max(tone - 1, 0) : tone + 2] = 0
        mask = (np.abs(gray.astype(np.int16) - tone) <= 1).astype(np.uint8)
        # Wide enough to close the gap that an arrow leaves where it crosses the patch
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=4)
        for i, (x, y, w, h, _) in enumerate(stats[:count].tolist()):
            if not i or h < low or w < 8:
                continue
            part = labels[y : y + h, x : x + w] == i
            # Without the pale seams of the arrow, which hang on the patch
            rows = np.flatnonzero(part.mean(axis=1) > 0.5)
            if not len(rows):
                continue
            part = part[rows[0] : rows[-1] + 1]
            columns = np.flatnonzero(part.mean(axis=0) > 0.3)
            if not low <= len(part) < 1.9 * side or len(columns) < 8:
                continue
            part = part[:, columns[0] : columns[-1] + 1]
            x, y, (h, w) = x + int(columns[0]), y + int(rows[0]), part.shape
            box = (x, y, w, h)
            if part.mean() < 0.6 or not anywhere and any(overlap(box, b) for b in boxes):
                continue
            rim = np.concatenate([part[0], part[-1], part[:, 0], part[:, -1]])
            around = gray[max(y - 3, 0) : y + h + 3, max(x - 3, 0) : x + w + 3]
            outside = np.concatenate([around[0], around[-1], around[:, 0], around[:, -1]])
            close = gray[max(y - 1, 0) : y + h + 1, max(x - 1, 0) : x + w + 1]
            ring = np.concatenate([close[0], close[-1], close[:, 0], close[:, -1]])
            is_apart = rim.mean() > 0.8 and np.median(outside) > tone + 2
            # The soft rims of letters have a tone in common as well, but paler page between them.
            is_apart &= (ring < tone - 60).mean() < 0.4
            is_apart &= (gray[y : y + h, x : x + w] > tone + 2).mean() < 0.05
            if is_apart and _is_filled_with_words(gray[y : y + h, x : x + w], tone):
                found.append(box)
    return found


def _is_filled_with_words(part: np.ndarray, tone: int) -> bool:
    """True if words reach from side to side. In a step there is room around them."""
    dark = part < tone - 60
    if dark.mean() < 0.03:
        return False
    core = dark[2:-2, 1:-1].astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    letters = stats[1:count][stats[1:count, 4] >= 4]
    if not len(letters):
        return False
    left, right = letters[:, 0].min(), (letters[:, 0] + letters[:, 2]).max()
    room = max(0.8 * float(np.percentile(letters[:, 3], 60)), 4.0)
    return max(left, core.shape[1] - right) <= room


def is_on_line(gray: np.ndarray, box: Box) -> bool:
    """True if a line runs up to the patch from outside."""
    x, y, w, h = box
    far = _RINGS[0] + 4
    left, top = max(x - far, 0), max(y - far, 0)
    window = gray[top : y + h + far, left : x + w + far]
    return bool(_line_ends(fine_ink(window), (x - left, y - top, w, h), _RINGS[0]))


def words_on_patches(gray: np.ndarray, plain: np.ndarray, patches: Iterable[Box]) -> np.ndarray:
    """The picture without the faint arrows under the words, which are taken from `plain`."""
    clear = gray.copy()
    for x, y, w, h in patches:
        part = plain[y : y + h, x : x + w]
        tone, ink = float(np.median(part)), float(np.percentile(part, 2))
        room = max((1.0 - _FAINT) * (tone - ink), 1.0)  # all that is as pale as the arrow is white
        clear[y : y + h, x : x + w] = np.clip((part - ink) / room, 0.0, 1.0) * 255.0
    return clear


def arrows_on_patches(gray: np.ndarray, plain: np.ndarray, patches: Iterable[Box]) -> np.ndarray:
    """The picture with the arrows drawn on in place of the words."""
    drawn = gray.copy()
    patches = list(patches)
    if not patches:
        return drawn
    for x, y, w, h in patches:
        around = gray[max(y - 3, 0) : y + h + 3, max(x - 3, 0) : x + w + 3]
        drawn[y : y + h, x : x + w] = int(np.median(np.concatenate([around[0], around[-1]])))
    ink = fine_ink(drawn)
    for box in patches:
        x, y, w, h = box
        for far in _RINGS:
            ends = _line_ends(ink, box, far)
            if len(ends) > 1:
                break
        ways = list(combinations(range(len(ends)), 2))
        part = gray[y : y + h, x : x + w]
        if len(ends) != 2:
            under = plain[y : y + h, x : x + w]
            dark = float(np.median(under)) - under > 0.2 * np.ptp(under)
            near = cv2.dilate(dark.astype(np.uint8), np.ones((3, 3), np.uint8))
            covered = {way: _covered(near, box, ends[way[0]], ends[way[1]]) for way in ways}
            ways = sorted((w for w in ways if covered[w] > _COVERED), key=lambda w: -covered[w])
        if not ways:  # beside an arrow, so as it was
            drawn[y : y + h, x : x + w] = part
        used: set[int] = set()
        for way in ways:
            if used & set(way):
                continue
            used |= set(way)
            a, b = (tuple(int(round(v)) for v in ends[i]) for i in way)
            cv2.line(drawn, a, b, int(min(gray[a[1], a[0]], gray[b[1], b[0]], 90)), 2)
    return drawn


def _line_ends(ink: np.ndarray, box: Box, far: int) -> list[tuple[float, float]]:
    """Where lines reach a patch, just outside of it."""
    x, y, w, h = box
    height, width = ink.shape
    near = _NEAR
    left, right = max(x - far, 0), min(x + w + far, width)
    top, bottom = max(y - far, 0), min(y + h + far, height)
    ring = np.zeros((bottom - top, right - left), np.uint8)
    ring[:] = ink[top:bottom, left:right]
    ring[
        max(y - near, 0) - top : y + h + near - top, max(x - near, 0) - left : x + w + near - left
    ] = 0
    # The dashes of one line are one end
    joined = cv2.morphologyEx(ring, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels = cv2.connectedComponents(joined, connectivity=8)
    middle = np.array([x + w / 2.0, y + h / 2.0])
    ends = []
    for i in range(1, count):
        ys, xs = np.nonzero((labels == i) & (ring > 0))
        points = np.stack([xs + left, ys + top], axis=1).astype(float)
        if len(points) < 3 or np.ptp(points, axis=0).max() > 90:
            continue
        gaps = np.maximum(np.abs(points - middle) - [w / 2.0, h / 2.0], 0).max(axis=1)
        if gaps.min() > max(near + 3, far - 6):  # it passes by
            continue
        close = points[gaps <= gaps.min() + 1.0].mean(axis=0)
        ends.append((float(close[0]), float(close[1])))
    return ends


def _covered(near: np.ndarray, box: Box, a: Sequence[float], b: Sequence[float]) -> float:
    """How much of the way between two ends has ink under the patch."""
    x, y, w, h = box
    points = np.rint(np.linspace(a, b, 80)).astype(int) - [x, y]
    points = points[(points >= 0).all(axis=1) & (points < [w, h]).all(axis=1)]
    return float((near[points[:, 1], points[:, 0]] > 0).mean()) if len(points) > 5 else 0.0
