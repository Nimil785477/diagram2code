# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Follow every arrow through the picture, so that it can be drawn again along the same way."""

from __future__ import annotations

import heapq
import math
from typing import Any

import cv2
import numpy as np

from diagram2code.predictors.arrowhead import fill_hollow_heads, head_score
from diagram2code.predictors.image_evidence import drawn_by_hand, reading_scale
from diagram2code.schema import Node
from diagram2code.vision.dashes import join_dashed_connectors
from diagram2code.vision.preprocess import fine_ink, is_paper, page_lines

Edge = tuple[int, int]

_LIFT = 7  # px between two strokes of one connector drawn by hand
_NEAR = 9.0  # px, a line that ends this close to a box touches it
_REACH = 34.0  # px, the same for arrows that stop short
_STRAIGHT = 0.045  # how far a straight arrow may stray from its chord, as a part of its length
_MIN_BEND = 5.0  # px it must stray at least to count as bent
_SQUARE = 6.0  # degrees a line of an elbow may lean, and more if drawn by hand
_WORD = 80.0  # px, widest word on a line that breaks it
_ROUND_CORNER = 14.0  # px, piece of an elbow up to which it is the rounding of a corner
_DASHED = 0.25  # part of an arrow that is gaps, at least, to call it dashed
_ARCH = 16  # px around a crossing where an arch over the other line is looked for
_TURN = 105.0  # degrees the lines of a zigzag turn at least, twice in opposite directions
_SHARED = (0.15, 0.25)  # part of an arrow on the line of another one: at most, if both are apart
_STEP = 26.0  # px between the points that describe a curve


def trace_arrows(
    gray: np.ndarray,
    nodes: list[Node],
    edges: list[Edge],
    dotted: np.ndarray | None = None,
) -> dict[Edge, dict]:
    """
    {edge: {"kind": ..., "path": [[x, y], ...], "trail": points}}, some with "dashed" or "jump"

    The kind is "straight", "elbow", "curved" or "zigzag".
    The path runs from the first box to the second, in pixels of the picture. The trail is the same
    way with all its points, right on the ink. Edges that cannot be followed are left out.
    `dotted` is a mask of lines that were rows of fine dots.
    """
    if not edges:
        return {}
    records: list[dict[str, Any]] = [{"id": str(n.id), "bbox": list(n.bbox)} for n in nodes]
    paper = is_paper(gray)
    scale = reading_scale(gray, records)
    if scale != 1.0:
        smooth = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=smooth)
    boxes = {n.id: tuple(float(v) * scale for v in n.bbox) for n in nodes}
    ink = fine_ink(gray)
    by_hand = paper or drawn_by_hand(
        ink, [{"id": str(i), "bbox": list(box)} for i, box in boxes.items()]
    )
    ink &= ~page_lines(ink, boxes.values())
    gaps = join_dashed_connectors(ink, list(boxes.values()))
    fill_hollow_heads(ink, list(boxes.values()))
    lines = ink.astype(np.uint8)
    for x, y, w, h in boxes.values():
        lines[max(int(y) - 1, 0) : int(y + h) + 2, max(int(x) - 1, 0) : int(x + w) + 2] = 0
    if by_hand:
        lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((_LIFT + 1, _LIFT + 1), np.uint8))

    found = {}
    ways: dict[Edge, np.ndarray] = {}
    both_ways = _both_ways(ink, lines, boxes, edges, by_hand)
    for source, target in edges:
        way = both_ways.get((source, target))
        if way is None:
            way = _follow(lines, boxes[source], boxes[target])
        if way is None:
            way = _across_a_gap(lines, boxes[source], boxes[target])
        if way is not None:
            ways[(source, target)] = way
    _part_ways(lines, boxes, ways)
    for (source, target), way in ways.items():
        way = np.vstack(
            [_to_border(way[0], boxes[source]), way, _to_border(way[-1], boxes[target])]
        )
        kind, points = _describe(way, by_hand)
        path = [[int(round(v / scale)) for v in point] for point in points]
        found[(source, target)] = {"kind": kind, "path": path, "trail": way / scale}
        is_dotted = dotted is not None and dotted.any() and _on(dotted, way / scale) > _DASHED
        if is_dotted or gaps.any() and _on(gaps, way) > _DASHED:
            found[(source, target)]["dashed"] = True
    # A line that passes under an arch is broken there, so it cannot be followed.
    middles = {i: np.array([x + w / 2, y + h / 2]) for i, (x, y, w, h) in boxes.items()}
    courses = {edge: np.array(route["path"], float) * scale for edge, route in found.items()}
    courses |= {e: np.array([middles[e[0]], middles[e[1]]]) for e in edges if e not in found}
    _mark_jumps(ink, found, courses, scale)
    return found


def _part_ways(lines: np.ndarray, boxes: dict[int, tuple], ways: dict[Edge, np.ndarray]) -> None:
    """
    Give each of two arrows that cross its own line, in place of the shortest way for both.

    Lines that really join share their last part, so there is no other way, and nothing changes.
    """
    _, strokes = cv2.connectedComponents(lines, connectivity=8)
    edges = list(ways)
    for i, a in enumerate(edges):
        for b in edges[i + 1 :]:
            if len({*a, *b}) != 3:
                continue
            best = None
            for moved, kept in ((a, b), (b, a)):
                taken = np.zeros(lines.shape, np.uint8)
                points = np.rint(ways[kept]).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(taken, [points], False, 1, 5)
                old, (source, target) = ways[moved], (boxes[i] for i in moved)
                if _on(taken, old) < _SHARED[1]:
                    continue
                apart = np.where(np.isin(strokes, np.unique(strokes[taken > 0])), 0, lines)
                new = _follow(apart.astype(np.uint8), source, target)
                if new is None:
                    new = _follow(lines, source, target, avoid=taken)
                if new is None or _on(taken, new) > _SHARED[0]:
                    continue
                if _length(new) > 1.8 * _length(old) + 60:
                    continue
                back = ways.get(moved[::-1])  # an arrow that runs the other way has its own line
                if back is not None:
                    theirs = np.zeros(lines.shape, np.uint8)
                    points = np.rint(back).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(theirs, [points], False, 1, 5)
                    if _on(theirs, new) > _SHARED[1]:
                        continue
                cost = _length(new) + _length(ways[kept]) + 2 * (_kinks(new) + _kinks(ways[kept]))
                if best is None or cost < best[0]:
                    best = cost, moved, new
            if best is not None:
                ways[best[1]] = best[2]


def _kinks(way: np.ndarray) -> float:
    """Degrees of all sharp turns of a way together. An arrow goes straight on at a crossing."""
    points = way[::8]
    if len(points) < 4:
        return 0.0
    course = np.diff(points, axis=0)
    angles = np.degrees(np.arctan2(course[:, 1], course[:, 0]))
    turns = np.abs((np.diff(angles) + 180.0) % 360.0 - 180.0)
    return float(np.maximum(turns - 20.0, 0.0).sum())


def _length(way: np.ndarray) -> float:
    return float(np.hypot(*np.diff(way, axis=0).T).sum())


def _both_ways(
    ink: np.ndarray, lines: np.ndarray, boxes: dict[int, tuple], edges: list[Edge], by_hand: bool
) -> dict[Edge, np.ndarray]:
    """The ways of arrows that run back and forth between two steps on two lines, as in a loop."""
    found = {}
    for a, b in edges:
        if a > b or (b, a) not in edges:
            continue
        one = _follow(lines, boxes[a], boxes[b])
        if one is None:
            continue
        rest = lines.copy()
        _, labels = cv2.connectedComponents(lines, connectivity=8)
        x, y = np.rint(one).astype(int).T
        rest[np.isin(labels, np.setdiff1d(labels[y, x], [0]))] = 0
        other = _follow(rest, boxes[a], boxes[b])
        if other is None:  # one line with a head at both ends
            continue
        if _points_ahead(ink, one, by_hand) < _points_ahead(ink, other, by_hand):
            one, other = other, one
        found[(a, b)], found[(b, a)] = one, other[::-1]
    return found


def _points_ahead(ink: np.ndarray, way: np.ndarray, by_hand: bool) -> float:
    """1.0 for a line with an arrowhead at its end, -1.0 for one with it at its start."""
    if len(way) < 12:
        return 0.0
    scores = []
    for end, inner in ((way[-1], way[-12]), (way[0], way[11])):
        back = (inner - end) / max(float(np.hypot(*(inner - end))), 1e-9)
        scores.append(head_score(ink, end, back, 0, 8, by_hand=by_hand))
    return scores[0] - scores[1]


def _mark_jumps(
    ink: np.ndarray, found: dict[Edge, dict], ways: dict[Edge, np.ndarray], scale: float
) -> None:
    """Mark arrows that hop over another one with a small arch. The place itself is blank."""
    edges = list(ways)
    for i, a in enumerate(edges):
        for b in edges[i + 1 :]:
            if set(a) & set(b):
                continue
            first, second = ways[a], ways[b]
            at = _crossing(first, second)
            if at is None:
                continue
            x, y = np.rint(at).astype(int)
            around = ink[max(y - _ARCH, 0) : y + _ARCH + 1, max(x - _ARCH, 0) : x + _ARCH + 1]
            middle = ink[max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3]
            if middle.any() or around.mean() < 0.04:
                continue
            strays = []
            for edge, way in ((a, first), (b, second)):
                if edge not in found:
                    strays.append(0.0)
                    continue
                trail = found[edge]["trail"] * scale
                near = trail[np.hypot(*(trail - at).T) < _ARCH]
                strays.append(_stray(near, way) if len(near) else 0.0)
            if max(strays) > 4.0:
                found[a if strays[0] >= strays[1] else b]["jump"] = True


def _stray(points: np.ndarray, way: np.ndarray) -> float:
    """How far points are at most from the straight pieces of a way."""
    away = np.full(len(points), np.inf)
    for a, b in zip(way, way[1:], strict=False):
        along = b - a
        share = np.clip((points - a) @ along / max(along @ along, 1e-9), 0, 1)
        away = np.minimum(away, np.hypot(*(points - a - share[:, None] * along).T))
    return float(away.max())


def _crossing(first: np.ndarray, second: np.ndarray) -> np.ndarray | None:
    for a, b in zip(first, first[1:], strict=False):
        for c, d in zip(second, second[1:], strict=False):
            u, v = b - a, d - c
            cross = u[0] * v[1] - u[1] * v[0]
            if abs(cross) < 1e-9:
                continue
            s = ((c - a)[0] * v[1] - (c - a)[1] * v[0]) / cross
            t = ((c - a)[0] * u[1] - (c - a)[1] * u[0]) / cross
            if 0.05 < s < 0.95 and 0.05 < t < 0.95:
                return a + s * u
    return None


def _on(mask: np.ndarray, way: np.ndarray) -> float:
    """Part of a way that lies on a mask."""
    near = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    x, y = np.rint(way).astype(int).T
    height, width = mask.shape
    return float(near[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)].mean())


def _away(points: np.ndarray, box) -> np.ndarray:
    """Distance of points from a box, 0 inside."""
    x, y, w, h = box
    dx = np.maximum(np.maximum(x - points[:, 0], points[:, 0] - x - w), 0.0)
    dy = np.maximum(np.maximum(y - points[:, 1], points[:, 1] - y - h), 0.0)
    return np.hypot(dx, dy)


def _across_a_gap(lines: np.ndarray, source, target) -> np.ndarray | None:
    """The way of an arrow that is broken by the word written on it."""
    count, labels = cv2.connectedComponents(lines, connectivity=8)
    ys, xs = np.nonzero(lines)
    if count < 3:
        return None
    points, member = np.stack([xs, ys], axis=1).astype(float), labels[ys, xs]
    parts = []
    for box in (source, target):
        nearest = np.full(count, np.inf)
        np.minimum.at(nearest, member, _away(points, box))
        parts.append(points[np.isin(member, np.flatnonzero(nearest <= _NEAR))])
    if not len(parts[0]) or not len(parts[1]):
        return None
    # Two ends that face each other, level or upright. The nearest ones belong together.
    best, gap = None, _WORD
    for axis in (0, 1):
        for end in parts[0]:
            facing = parts[1][np.abs(parts[1][:, axis] - end[axis]) <= 2.0]
            if len(facing):
                far = np.abs(facing[:, 1 - axis] - end[1 - axis])
                if far.min() < gap:
                    best, gap = (end, facing[int(far.argmin())]), float(far.min())
    if best is None:
        return None
    bridged = lines.copy()
    ends = [tuple(int(v) for v in np.rint(point)) for point in best]
    cv2.line(bridged, ends[0], ends[1], 1, 2)
    return _follow(bridged, source, target)


def _to_border(point: np.ndarray, box) -> np.ndarray:
    x, y, w, h = box
    return np.array([min(max(point[0], x), x + w), min(max(point[1], y), y + h)])


def _follow(
    lines: np.ndarray, source, target, avoid: np.ndarray | None = None
) -> np.ndarray | None:
    """
    Shortest way along ink from one box to another, as (n, 2) points. None if there is none.

    Ink on the mask `avoid` is only crossed, not followed, where there is another way.
    """
    count, labels = cv2.connectedComponents(lines, connectivity=8)
    ys, xs = np.nonzero(lines)
    points = np.stack([xs, ys], axis=1).astype(float)
    if not len(points):
        return None
    from_source, from_target = _away(points, source), _away(points, target)
    member = labels[ys, xs]
    nearest = np.full((2, count), np.inf)
    np.minimum.at(nearest[0], member, from_source)
    np.minimum.at(nearest[1], member, from_target)
    # Of all strokes that come near both boxes, the one that comes nearest.
    usable = (nearest.min(axis=0) <= _NEAR) & (nearest.max(axis=0) <= _REACH)
    if not usable.any():
        usable = nearest.max(axis=0) <= _REACH
    if not usable.any():
        return None
    best = int(np.where(usable, nearest.sum(axis=0), np.inf).argmin())
    mine = member == best
    index = np.full(lines.shape, -1, np.int32)
    points, from_source, from_target = points[mine], from_source[mine], from_target[mine]
    index[ys[mine], xs[mine]] = np.arange(len(points))
    # Prefer the middle of a line, or the way would cut every corner.
    depth = cv2.distanceTransform((index >= 0).astype(np.uint8), cv2.DIST_L2, 3)
    rough = 1.0 + 1.5 / np.maximum(depth[ys[mine], xs[mine]], 0.5)
    reach = 2.5
    if avoid is not None:
        rough *= np.where(avoid[ys[mine], xs[mine]] > 0, 8.0, 1.0)
        reach = _NEAR

    starts = np.flatnonzero(from_source <= from_source.min() + reach)
    ends = from_target <= from_target.min() + reach
    cost = np.full(len(points), np.inf)
    before = np.full(len(points), -1, np.int64)
    queue = [(0.0, int(i)) for i in starts]
    cost[starts] = 0.0
    height, width = lines.shape
    steps = [(dx, dy, math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    last = -1
    while queue:
        spent, i = heapq.heappop(queue)
        if spent > cost[i]:
            continue
        if ends[i]:
            last = i
            break
        x, y = int(points[i, 0]), int(points[i, 1])
        for dx, dy, length in steps:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height:
                j = index[ny, nx]
                if j >= 0 and spent + length * rough[j] < cost[j]:
                    cost[j] = spent + length * rough[j]
                    before[j] = i
                    heapq.heappush(queue, (cost[j], int(j)))
    if last < 0:
        return None
    way = []
    while last >= 0:
        way.append(points[last])
        last = int(before[last])
    way = np.array(way[::-1])
    return _smooth(way) if len(way) >= 6 else None


def _smooth(way: np.ndarray, reach: int = 3) -> np.ndarray:
    padded = np.concatenate([np.repeat(way[:1], reach, 0), way, np.repeat(way[-1:], reach, 0)])
    kernel = np.ones(2 * reach + 1) / (2 * reach + 1)
    return np.stack([np.convolve(padded[:, k], kernel, "valid") for k in (0, 1)], axis=1)


def _describe(way: np.ndarray, by_hand: bool) -> tuple[str, np.ndarray]:
    """The kind of an arrow, and the few points that are enough to draw it."""
    slack = 1.6 if by_hand else 1.0
    chord = way[-1] - way[0]
    length = max(float(np.hypot(*chord)), 1.0)
    offset = way - way[0]
    stray = np.abs(offset[:, 0] * chord[1] - offset[:, 1] * chord[0]) / length
    if stray.max() <= max(_MIN_BEND, _STRAIGHT * length) * slack:
        ends = way[[0, -1]]
        for axis in (0, 1):  # nearly upright or level was meant to be so
            if abs(chord[axis]) < 0.035 * length:
                ends[:, axis] = ends[:, axis].mean()
        return "straight", ends
    corners = _corners(way, 3.0 * slack)
    if _is_zigzag(corners):
        return "zigzag", corners
    if _is_square(corners, (3.5 if by_hand else 1.0) * _SQUARE):
        return "elbow", _squared(corners)
    steps = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(way, axis=0).T))])
    count = int(np.clip(round(steps[-1] / _STEP), 3, 14)) + 1
    at = np.linspace(0, steps[-1], count)
    return "curved", np.stack([np.interp(at, steps, way[:, k]) for k in (0, 1)], axis=1)


def _corners(way: np.ndarray, slack: float) -> np.ndarray:
    line = way.astype(np.float32).reshape(-1, 1, 2)
    corners = cv2.approxPolyDP(line, slack, False).reshape(-1, 2).astype(float)
    # Short pieces at a corner come from its rounding.
    kept = [corners[0]]
    for point in corners[1:-1]:
        if np.hypot(*(point - kept[-1])) > 7.0:
            kept.append(point)
    return np.array([*kept, corners[-1]])


def _is_square(corners: np.ndarray, lean: float) -> bool:
    if not 3 <= len(corners) <= 7:
        return False
    for a, b in zip(corners, corners[1:], strict=False):
        dx, dy = np.abs(b - a)
        long, short = max(dx, dy), min(dx, dy)
        if long > 14 and math.degrees(math.atan2(short, long)) > lean:
            return False
    return True


def _is_zigzag(corners: np.ndarray) -> bool:
    """True for a flash: the line turns back sharply, and then back again."""
    if not 4 <= len(corners) <= 7:
        return False
    steps = np.diff(corners, axis=0)
    angle = np.degrees(np.arctan2(steps[:, 1], steps[:, 0]))
    turns = (np.diff(angle) + 180) % 360 - 180
    sharp = [turn for turn in turns if abs(turn) > _TURN]
    return len(sharp) == 2 and sharp[0] * sharp[1] < 0


def _squared(corners: np.ndarray) -> np.ndarray:
    """The same way with every line level or upright, and without the slant of round corners."""
    pieces: list[list[float]] = []  # axis that stays the same, its value, length
    last = len(corners) - 2
    for i, (a, b) in enumerate(zip(corners, corners[1:], strict=False)):
        dx, dy = np.abs(b - a)
        long, short = max(dx, dy), min(dx, dy)
        if i not in (0, last) and (long < _ROUND_CORNER or short > 0.5 * long):
            continue
        axis = 1 if dx >= dy else 0
        level = float((a if i == 0 else b if i == last else (a + b) / 2)[axis])
        if pieces and pieces[-1][0] == axis:  # one line in two parts
            if long > pieces[-1][2] or i == last:
                pieces[-1][1:] = [level if len(pieces) > 1 else pieces[-1][1], float(long)]
            continue
        pieces.append([axis, level, float(long)])
    if len(pieces) < 2:
        return corners
    points = [corners[0].copy()]
    for first, second in zip(pieces, pieces[1:], strict=False):
        point = np.zeros(2)
        point[int(first[0])], point[int(second[0])] = first[1], second[1]
        points.append(point)
    points.append(corners[-1].copy())
    points[0][int(pieces[0][0])] = pieces[0][1]
    points[-1][int(pieces[-1][0])] = pieces[-1][1]
    return np.array(points)
