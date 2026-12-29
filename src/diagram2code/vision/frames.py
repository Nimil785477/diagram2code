# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""
Frames around a group of steps, as the subgraphs of Mermaid.

Their borders look like arrows that run past the steps, and pieces of them like steps.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

Box = tuple[int, int, int, int]

_PALE = 60  # levels the fill of a frame is darker than the page, at most
_WIDEST = 6  # px, border of a frame
_AS_DARK = 100  # tone of a border that may be as dark as an arrow
_CROSSING = 21  # px of a border that an arrow covers, at most
_CLOSED = 0.9  # part of the way around that has a border


def without_frames(gray: np.ndarray, plain: np.ndarray, boxes: Sequence[Box]) -> np.ndarray:
    """
    `gray` without the borders and fills of frames with steps in them, or `gray` if it has none.

    The frames are looked for in `plain`, the picture as it is, but dark on light.
    """
    if not boxes:
        return gray
    side = float(np.median([min(box[2:]) for box in boxes]))
    edge = np.concatenate([plain[0], plain[-1], plain[:, 0], plain[:, -1]])
    page = int(np.bincount(edge).argmax())
    tones = np.bincount(plain.ravel(), minlength=256)
    tones[: max(page - _PALE, 0)] = 0
    length = max(int(0.4 * side), 12)
    step = float(np.median([box[2] * box[3] for box in boxes]))
    found: list[tuple[Box, int, np.ndarray, np.ndarray]] = []
    loose: list[tuple[Box, np.ndarray]] = []  # without a clear border
    for _ in range(4):
        tone = int(tones.argmax())
        if tones[tone] < 2 * side**2:
            break
        tones[max(tone - 1, 0) : tone + 2] = 0
        mask = (np.abs(plain.astype(np.int16) - tone) <= 1).astype(np.uint8)
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        # Arrows and words do not split a frame, the borders of other frames in it do. These are
        # mostly paler than arrows. If not, all long lines count.
        pale = (1 - mask) & (cv2.erode(plain, np.ones((3, 3), np.uint8)) > _AS_DARK)
        regions = []
        for lines in (pale.astype(np.uint8), 1 - mask):
            split = joined.copy()
            for shape in ((1, length), (length, 1)):
                line = cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
                # Also where an arrow crosses it
                over = np.ones((min(shape[0], _CROSSING), min(shape[1], _CROSSING)), np.uint8)
                split[cv2.morphologyEx(line, cv2.MORPH_CLOSE, over) > 0] = 0
            count, labels, stats, _ = cv2.connectedComponentsWithStats(split, connectivity=4)
            regions += [(labels, i, *stats[i].tolist()) for i in range(1, count)]
        for labels, i, x, y, w, h, _ in regions:
            if min(w, h) < 1.2 * side or w * h < 2 * step:
                continue
            part = labels[y : y + h, x : x + w] == i
            rows, columns = (np.flatnonzero(part.mean(axis=k) > 0.4) for k in (1, 0))
            if not len(rows) or not len(columns):
                continue
            part = part[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
            x, y, (h, w) = x + int(columns[0]), y + int(rows[0]), part.shape
            sides = (part[:4].any(0), part[-4:].any(0), part[:, :4].any(1), part[:, -4:].any(1))
            if min(float(s.mean()) for s in sides) < 0.7:
                continue
            border = _border(plain, (x, y, w, h), tone)
            fill = np.zeros(gray.shape, bool)
            fill[y : y + h, x : x + w] = part & (mask[y : y + h, x : x + w] > 0)
            if border is None and tone != page:
                loose.append(((x, y, w, h), fill))
            if border is not None:
                found.append(((x, y, w, h), tone, border, fill))
    # What looks the same as a frame with steps is one too, even if its steps were not found.
    # So are lanes: three or more frames beside each other that end on one line.
    lanes = _lanes([box for box, *_ in found], 3 * side)
    sure = {tone for box, tone, _, _ in found if box in lanes or _holds_steps(box, boxes)}
    clean = gray.copy() if sure else gray
    blank = max(page, int(gray.max()))
    for _, tone, border, fill in found:
        if tone in sure:
            clean[border | fill] = blank
    for box, fill in loose:
        if any(_beside(box, lane) for lane in lanes):
            clean[fill] = blank
    if lanes:
        _clear_headings(clean, plain, lanes, side, blank)
    return clean


def _beside(a: Box, b: Box) -> bool:
    """True if two lanes lie in one row."""
    return any(abs(a[k] - b[k]) < 6 and abs(a[k + 2] - b[k + 2]) < 9 for k in (0, 1))


def _clear_headings(
    clean: np.ndarray, plain: np.ndarray, lanes: set[Box], side: float, blank: int
) -> None:
    """Take out the lines and fills between the headings at the start of lanes, in place."""
    left, top = min(b[0] for b in lanes), min(b[1] for b in lanes)
    right, bottom = max(b[0] + b[2] for b in lanes), max(b[1] + b[3] for b in lanes)
    room = round(1.6 * side)
    runs_down = sum(b[3] > b[2] for b in lanes) > len(lanes) / 2
    if runs_down:
        rows, columns = slice(max(top - room, 0), top + 4), slice(max(left - 8, 0), right + 8)
    else:
        rows, columns = slice(max(top - 8, 0), bottom + 8), slice(max(left - room, 0), left + 4)
    part = plain[rows, columns]
    drawn = np.zeros(part.shape, np.uint8)
    dark = (part < int(np.bincount(plain.ravel()).argmax()) - 12).astype(np.uint8)
    for shape in ((1, max(round(0.6 * side), 12)), (max(round(0.3 * side), 9), 1)):
        drawn |= cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
    clean[rows, columns][cv2.dilate(drawn, np.ones((3, 3), np.uint8)) > 0] = blank


def _lanes(frames: list[Box], long: float) -> set[Box]:
    lanes: set[Box] = set()
    for near, size in ((0, 2), (1, 3)):  # lanes that run across, and lanes that run down
        for one in frames:
            end = one[near] + one[size]
            row = {b for b in frames if abs(b[near] + b[size] - end) < 5 and b[size] > long}
            if len({b[1 - near] // 8 for b in row}) >= 3:
                lanes |= row
    return lanes


def _holds_steps(frame: Box, boxes: Sequence[Box]) -> bool:
    x, y, w, h = frame
    for a, b, c, d in boxes:
        if x + 3 < a and y + 3 < b and a + c < x + w - 3 and b + d < y + h - 3:
            if c * d < 0.6 * w * h:
                return True
    return False


def _border(gray: np.ndarray, frame: Box, tone: int) -> np.ndarray | None:
    """Mask of the line around a frame, without the arrows that cross it. None if it has none."""
    x, y, w, h = frame
    height, width = gray.shape
    mask = np.zeros(gray.shape, bool)
    reach, bordered, total = _WIDEST + 3, 0, 0
    # Every side as (along, away from the frame), beginning 3 px inside
    for view, out, level, start, stop in (
        (gray[::-1], mask[::-1], height - 1 - y, x, x + w),
        (gray, mask, y + h - 1, x, x + w),
        (gray.T[::-1], mask.T[::-1], width - 1 - x, y, y + h),
        (gray.T, mask.T, x + w - 1, y, y + h),
    ):
        strip = view[max(level - 2, 0) : level + reach, start:stop].astype(np.int16)
        if len(strip) < reach + 2:
            strip = np.pad(strip, ((0, reach + 2 - len(strip)), (0, 0)), constant_values=255)
        line = float(np.median(strip[3:].min(axis=0)))
        if line > tone - 12:
            return None
        dark = strip < tone - 10
        bordered += int(dark[2:].any(axis=0).sum())
        total += strip.shape[1]
        rows = np.flatnonzero(dark.mean(axis=1) > 0.5)
        if not len(rows) or np.ptp(rows) >= _WIDEST:
            return None
        first, last = max(int(rows[0]) - 1, 0), int(rows[-1]) + 1
        # An arrow is darker than the line, or else it is there on both sides of it.
        near = np.ones((1, 7), np.uint8)
        ends = dark[[max(first - 1, 0), min(last + 1, len(dark) - 1)]].astype(np.uint8)
        crossed = (cv2.dilate(ends, near) > 0).all(axis=0)
        base = max(level - 2, 0)
        lo, hi = max(start - _WIDEST, 0), min(stop + _WIDEST, view.shape[1])
        keep = np.zeros(hi - lo, bool)
        if line < _AS_DARK:
            keep[start - lo : start - lo + len(crossed)] = crossed
        band = np.s_[base + first : base + last + 1, lo:hi]
        out[band] |= ~keep & (view[band] > line - 25)
    return mask if bordered >= _CLOSED * total else None
