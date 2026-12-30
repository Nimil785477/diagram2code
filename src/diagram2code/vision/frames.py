# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""
Frames around a group of steps, as the subgraphs of Mermaid.

Their borders look like arrows that run past the steps, and pieces of them like steps.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from .preprocess import page_color

Box = tuple[int, int, int, int]

_COLOURED = 14  # levels between the page and a lane with a colour of its own, at least
_SAME_SHADE = 6  # levels by which pixels of one colour differ, at most
_LARGE = 4.0  # area of a lane next to that of a step, at least
_MOSTLY = 0.6  # part of the ring around a step that has the colour of its lane
_LINE = 30  # levels by which the outline of a frame is darker than what is around it

_PALE = 60  # levels the fill of a frame is darker than the page, at most
_MANY = 400  # thin lines, above which a picture is not looked at line by line
_WIDEST = 6  # px, border of a frame
_AS_DARK = 100  # tone of a border that may be as dark as an arrow
_CROSSING = 21  # px of a border that an arrow covers, at most
_CLOSED = 0.9  # part of the way around that has a border


def without_lanes(bgr: np.ndarray, boxes: Sequence[Box]) -> np.ndarray:
    """
    `bgr` with the page in place of large areas of one colour that steps lie on, or `bgr` itself.

    Such are the lanes of a process chart. The edge of a lane looks like a line, the gap between two
    of them like a flat box, and a step on it is not a dark shape on a white page.
    """
    page = page_color(bgr).astype(np.int16)
    step = float(np.median([box[2] * box[3] for box in boxes] or [0.0]))
    grounds = [ground for box in boxes if (ground := _around(bgr, box)) is not None]
    out, wide = bgr, bgr.astype(np.int16)
    done: list[np.ndarray] = []
    for ground in grounds:
        same = sum(np.abs(ground - other).max() <= _SAME_SHADE for other in grounds)
        if (
            same < 2
            or np.abs(ground - page).max() <= _COLOURED
            or any(np.abs(ground - other).max() <= _SAME_SHADE for other in done)
        ):
            continue
        done.append(ground)
        flat = (np.abs(wide - ground).max(axis=2) <= _SAME_SHADE).astype(np.uint8)
        area = cv2.morphologyEx(flat, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(area, connectivity=4)
        large = stats[:, cv2.CC_STAT_AREA] > _LARGE * step
        large[0] = False
        area = large[labels]
        if not area.any() or _is_outlined(wide, area, np.minimum(ground, page)):
            continue
        # All that is drawn on it gets lighter or darker with it, apart from the steps.
        hull = np.zeros(area.shape, np.uint8)
        contours, _ = cv2.findContours(
            area.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(hull, contours, -1, 1, cv2.FILLED)
        rim = (cv2.dilate(hull, np.ones((7, 7), np.uint8)) > 0) & (hull == 0)
        for x, y, w, h in boxes:
            hull[max(int(y) - 1, 0) : int(y + h) + 2, max(int(x) - 1, 0) : int(x + w) + 2] = 0
        if out is bgr:
            out = bgr.copy()
        moved = np.clip(wide * (page / np.maximum(ground, 1)), 0, 255).astype(np.uint8)
        out[hull > 0] = moved[hull > 0]
        low, high = np.minimum(ground, page) - 4, np.maximum(ground, page) + 4
        between = ((wide >= low) & (wide <= high)).all(axis=2)
        out[(flat > 0) & area | rim & between] = page
    return out


def _around(bgr: np.ndarray, box: Box) -> np.ndarray | None:
    """The colour all around a box, or None if there is no such colour."""
    x, y, w, h = box
    near, far = 0.3 * min(w, h), 0.45 * min(w, h)
    left, top = max(int(x - far), 0), max(int(y - far), 0)
    part = bgr[top : int(y + h + far) + 1, left : int(x + w + far) + 1]
    ring = np.ones(part.shape[:2], bool)
    ring[
        max(int(y - near) - top, 0) : int(y + h + near) + 1 - top,
        max(int(x - near) - left, 0) : int(x + w + near) + 1 - left,
    ] = False
    pixels = part[ring].astype(np.int16)
    if len(pixels) < 20:
        return None
    colour = np.median(pixels, axis=0).astype(np.int16)
    alike = (np.abs(pixels - colour).max(axis=1) <= _SAME_SHADE).mean()
    return colour if alike > _MOSTLY else None


def _is_outlined(wide: np.ndarray, area: np.ndarray, paler: np.ndarray) -> bool:
    """True if a line runs around an area that is darker than both the area and the page."""
    mask = area.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.drawContours(np.zeros_like(mask), contours, -1, 1, cv2.FILLED)
    rim = (cv2.dilate(hull, np.ones((7, 7), np.uint8)) > 0) & (hull == 0)
    inner = hull > cv2.erode(hull, np.ones((3, 3), np.uint8))
    dark = (wide < paler - _LINE).all(axis=2) & rim
    near = cv2.dilate(dark.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return bool(near[inner].mean() > 0.5)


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
        for has_arrows, lines in enumerate((pale.astype(np.uint8), 1 - mask)):
            split = joined.copy()
            shapes = (1, length), (length, 1)
            long = [cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones(s, np.uint8)) for s in shapes]
            if has_arrows:
                long = _without_arrows(long, boxes)
            for shape, line in zip(shapes, long, strict=True):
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


def _without_arrows(long: list[np.ndarray], boxes: Sequence[Box]) -> list[np.ndarray]:
    """
    The horizontal and the vertical lines without those of arrows.

    A line of a frame ends on other lines of frames. That of an arrow ends at a step or in a bend
    that leads to one.
    """
    kept: list[dict[int, tuple[int, int, int]]] = []  # thin lines: where they are, begin and end
    drawn, free = [], []
    for k, line in enumerate(long):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(line, connectivity=8)
        sizes = stats[:, 3 - k]
        thin = np.flatnonzero(sizes[1:] <= _WIDEST) + 1
        across = stats[:, 1 - k] + sizes // 2
        first, last = stats[:, k], stats[:, k] + stats[:, 2 + k] - 1
        kept.append({int(i): (int(across[i]), int(first[i]), int(last[i])) for i in thin})
        drawn.append(labels)
        free.append(np.ones(count, bool))
    if max(len(lines) for lines in kept) > _MANY:
        return long
    near = [(b[0] - 5, b[1] - 5, b[0] + b[2] + 5, b[1] + b[3] + 5) for b in boxes]

    def ends_well(k: int, across: int, end: int) -> bool:
        x, y = (end, across) if k == 0 else (across, end)
        if any(a <= x <= c and b <= y <= d for a, b, c, d in near):
            return False
        height, width = drawn[0].shape
        if min(x, y) < 4 or x > width - 5 or y > height - 5:
            return True
        around = drawn[1 - k][max(y - 4, 0) : y + 5, max(x - 4, 0) : x + 5]
        return bool(free[1 - k][around[around > 0]].any())

    changed = True
    while changed:
        changed = False
        for k in (0, 1):
            for i, (across, first, last) in list(kept[k].items()):
                if not (ends_well(k, across, first) and ends_well(k, across, last)):
                    free[k][i] = False
                    del kept[k][i]
                    changed = True
    return [np.where(free[k][drawn[k]], line, 0).astype(np.uint8) for k, line in enumerate(long)]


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
