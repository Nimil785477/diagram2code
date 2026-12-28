# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Find lines drawn as a row of dashes, and join the dashes of connectors.

All sizes are in pixels of a picture where a typical node is 62 px high.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Box = tuple[float, float, float, float]

_DASH = (4.0, 30.0)  # px, length of one dash
_THICK = 7.0  # px, thickness of one dash, at most
_SLIM = 1.35  # length of a dash next to its thickness, at least
_GAP = 16.0  # px between two dashes, at most
_LEAN = 0.55  # how far the next dash may be off the line, as a part of its distance
_FEWEST = 3
_FEWEST_DOTS = 6
_STRAIGHT = 0.8  # cosine of the angle between two rows that are one, at least
_ALIKE = 3.2  # size of a dash next to that of its neighbours, at most
_REACH = 34.0  # px between the last whole dash and a box that a connector ends at


@dataclass(frozen=True)
class Chain:
    """Middles of the dashes in order, with both ends of the line."""

    points: np.ndarray
    labels: tuple[int, ...]


def _dash_list(
    ink: np.ndarray,
) -> list[tuple[int, np.ndarray, np.ndarray, float]]:
    """(label, middle, direction, length) of every stroke that could be a dash or a dot."""
    count, labels, stats, middles = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8
    )
    found = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not _DASH[0] <= max(w, h) <= _DASH[1] or area < 5:
            continue
        ys, xs = np.nonzero(labels[y : y + h, x : x + w] == i)
        points = np.stack([xs, ys], axis=1).astype(float)
        points -= points.mean(axis=0)
        spread, axes = np.linalg.eigh(points.T @ points / len(points))
        length = float(np.sqrt(12 * max(spread[1], 0.0) + 1))
        thick = float(np.sqrt(12 * max(spread[0], 0.0) + 1))
        if thick <= _THICK and area > 0.6 * length * thick:
            # A dot has no direction.
            axis = axes[:, 1] if length >= _SLIM * thick else np.zeros(2)
            found.append((i, middles[i].astype(float), axis, length))
    return found


def find_chains(ink: np.ndarray) -> list[Chain]:
    """Rows of at least three dashes that follow each other, also around bends."""
    marks = _dash_list(ink)
    dashes = [mark for mark in marks if mark[2].any()]
    if len(marks) < _FEWEST:
        return []
    middles = np.array([d[1] for d in dashes])
    follows: dict[tuple[int, int], int] = {}
    for i, (_, middle, axis, length) in enumerate(dashes):
        for way in (1, -1):
            ahead = axis * way
            offset = middles - middle
            along = offset @ ahead
            across = np.abs(offset @ np.array([-ahead[1], ahead[0]]))
            sizes = np.array([d[3] for d in dashes])
            gap = np.hypot(*offset.T) - (length + sizes) / 2
            turned = np.abs(np.array([d[2] @ axis for d in dashes]))
            fits = (along > 1) & (gap <= _GAP) & (across <= _LEAN * along) & (turned > 0.75)
            fits &= (sizes < _ALIKE * length) & (sizes > length / _ALIKE)
            fits[i] = False
            if fits.any():
                follows[(i, way)] = int(np.where(fits, gap + 4 * across, np.inf).argmin())
    # Two dashes are neighbours if each is the next one of the other.
    near: dict[int, set[int]] = {i: set() for i in range(len(dashes))}
    for (i, _), j in follows.items():
        if i in (follows.get((j, 1)), follows.get((j, -1))):
            near[i].add(j)
            near[j].add(i)
    rows, seen = [], set()
    for first in sorted(near, key=lambda k: len(near[k])):
        if first in seen or not near[first]:
            continue
        order, current = [first], first
        seen.add(first)
        while True:
            onward = [k for k in near[current] if k not in seen]
            if not onward:
                break
            current = onward[0]
            seen.add(current)
            order.append(current)
        if len(order) >= _FEWEST:
            rows.append([dashes[k] for k in order])
    chains = []
    for row in _grown(rows, marks):
        points = np.array([mark[1] for mark in row])
        for end, inner in ((0, 1), (-1, -2)):
            ahead = points[end] - points[inner]
            ahead /= max(np.hypot(*ahead), 1e-6)
            points[end] = points[end] + ahead * row[end][3] / 2
        chains.append(Chain(points, tuple(mark[0] for mark in row)))
    return chains


def _heading(row: list) -> np.ndarray:
    """The direction in which a row leaves its last mark."""
    ahead = row[-1][1] - row[-min(5, len(row))][1]
    return ahead / max(np.hypot(*ahead), 1e-6)


def _grown(rows: list[list], marks: list) -> list[list]:
    """
    The rows, continued through dots and joined where one goes on as another.

    A row has a direction of its own, so it can go on where a single dot does not tell one. Then
    the rows of nothing but dots, which have to be longer.
    """
    middles = np.array([mark[1] for mark in marks])
    sizes = np.array([mark[3] for mark in marks])
    place = {mark[0]: k for k, mark in enumerate(marks)}
    owner: dict[int, int] = {place[mark[0]]: i for i, row in enumerate(rows) for mark in row}

    def next_of(i: int) -> int | None:
        """The mark at which row i goes on beyond its last one."""
        row = rows[i]
        tip, ahead = row[-1], _heading(row)
        usual = float(np.median([mark[3] for mark in row]))
        owned = np.isin(np.arange(len(marks)), [*owner])
        offset = middles - tip[1]
        along = offset @ ahead
        across = np.abs(offset @ np.array([-ahead[1], ahead[0]]))
        gap = np.hypot(*offset.T) - (tip[3] + sizes) / 2
        fits = (along > 1) & (gap <= _GAP) & (across <= _LEAN * along)
        # Where two rows cross, a few dots run together and are missing.
        fits |= (along > 1) & (gap <= 2 * _GAP) & (across <= _LEAN / 4 * along) & owned
        fits &= (sizes < _ALIKE * usual) & (sizes > usual / _ALIKE)
        for k in np.flatnonzero(fits):
            if k in owner:
                # Another row can only be joined at one of its ends, and where it goes on.
                other = rows[owner[k]]
                fits[k] = owner[k] != i and any(
                    end[-1][0] == marks[k][0] and -_heading(end) @ ahead > _STRAIGHT
                    for end in (other, other[::-1])
                )
        return int(np.where(fits, gap + 4 * across, np.inf).argmin()) if fits.any() else None

    def grow(i: int) -> None:
        for _ in range(2):  # one end, then the other
            while (k := next_of(i)) is not None:
                more = [marks[k]]
                if k in owner:
                    j = owner[k]
                    more = rows[j] if rows[j][0][0] == marks[k][0] else rows[j][::-1]
                    rows[j] = []
                rows[i].extend(more)
                owner.update({place[mark[0]]: i for mark in more})
            rows[i].reverse()

    for i in sorted(range(len(rows)), key=lambda k: -len(rows[k])):
        if rows[i]:
            grow(i)
    for k in range(len(marks)):
        if k in owner:
            continue
        away = np.hypot(*(middles - middles[k]).T)
        away[[k, *owner]] = np.inf
        near = int(away.argmin())
        if away[near] > _GAP + sizes[k] or not 1 / _ALIKE < sizes[near] / sizes[k] < _ALIKE:
            continue
        i = len(rows)
        rows.append([marks[k], marks[near]])
        owner.update({k: i, near: i})
        grow(i)
        if len(rows[i]) < _FEWEST_DOTS:
            for mark in rows[i]:
                del owner[place[mark[0]]]
            rows[i] = []
    return [row for row in rows if row]


def _away(point: np.ndarray, box: Box) -> float:
    x, y, w, h = box
    dx = max(x - point[0], point[0] - x - w, 0.0)
    dy = max(y - point[1], point[1] - y - h, 0.0)
    return float(np.hypot(dx, dy))


def join_dashed_connectors(ink: np.ndarray, boxes: list[Box]) -> np.ndarray:
    """
    Close the gaps of dashed lines that run from one box to another, in place.

    Returns a mask of what was added. Frames and notes keep their dashes.
    """
    added = np.zeros(ink.shape, np.uint8)
    if len(boxes) < 2:
        return added > 0
    outside = ink.copy()
    for x, y, w, h in boxes:
        outside[max(int(y) - 2, 0) : int(y + h) + 3, max(int(x) - 2, 0) : int(x + w) + 3] = False
    for chain in find_chains(outside):
        ends = []
        for end, inner in ((0, 1), (-1, -2)):
            ahead = chain.points[end] - chain.points[inner]
            ahead /= max(np.hypot(*ahead), 1e-6)
            away = [_away(chain.points[end] + ahead * 4, box) for box in boxes]
            nearest = int(np.argmin(away))
            if away[nearest] > _REACH:
                break
            ends.append((nearest, end, ahead))
        if len(ends) < 2 or ends[0][0] == ends[1][0]:
            continue
        line = np.rint(chain.points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(added, [line], False, 1, 2)
        for box, end, ahead in ends:  # up to the arrowhead, or to the box
            start = chain.points[end]
            for far in np.arange(3.0, _REACH):
                x, y = np.rint(start + ahead * far).astype(int)
                if not (0 <= x < ink.shape[1] and 0 <= y < ink.shape[0]):
                    break
                if ink[y, x] or _away(np.array([x, y], float), boxes[box]) <= 1:
                    tip = (int(x), int(y))
                    cv2.line(added, tuple(int(v) for v in np.rint(start)), tip, 1, 2)
                    break
    new = (added > 0) & ~ink
    ink |= new
    return new
