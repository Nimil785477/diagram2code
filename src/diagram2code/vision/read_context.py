# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Read what surrounds the steps of a chart: notes, groups, lanes, legends and left out steps.

None of these is a step, and none is an arrow. They are read after the nodes are known, at a size
where a typical node is 62 px high.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from diagram2code.vision.dashes import find_chains
from diagram2code.vision.extract_labels import read_words
from diagram2code.vision.preprocess import fine_ink, is_paper, on_blank_paper, page_lines

Box = tuple[float, float, float, float]

_SIDE = 62.0  # px, short side of a typical node at the size used here
_MAX_SIDE = 3000  # px, largest picture to work on
_LONG = 80  # px, shortest side of a frame
_PIECE = 13  # px, a stroke that leans is found in pieces this long
_LEAN = 9  # px a side of a frame may wander, drawn with a pen
_HOLE = 60  # px that an arrow may hide of a dashed line it crosses
_CORNER = 20  # px that may be open at the corner of a frame
_OPEN_CORNER = 48  # px, the same where a dash that bends around the corner is missing
_LEGEND = 7 * _SIDE  # px, longest side of a legend
_FEW_LINES = 7  # lines over the whole page. Ruled paper has more
_SHORT = 6  # px that a line between two lanes may be shorter than the chart
_BRACKET = (26, 110)  # px, height of the bracket of a note
_TICK = (6, 26)  # px, length of its two short ends
_DOT = (3, 15)  # px, size of one of the dots for left out steps


@dataclass
class Frame:
    """A region with a name: a group of steps, a lane or a legend."""

    kind: str  # "group", "lane" or "key"
    box: Box
    steps: list[int]
    label: str = ""


@dataclass
class Context:
    notes: dict[int, str] = field(default_factory=dict)  # node: text beside it
    frames: list[Frame] = field(default_factory=list)
    skips: list[tuple[int, int]] = field(default_factory=list)  # steps left out between two nodes
    extra: set[int] = field(default_factory=set)  # nodes that only explain the drawing


@dataclass(frozen=True)
class _Line:
    at: float  # place across the line
    start: float
    end: float
    dashed: bool


def read_context(
    gray: np.ndarray, boxes: dict[int, Box], edges: list[tuple[int, int]], *, words: bool = True
) -> Context:
    """Everything around the nodes. `words=False` leaves the text out, which is much faster."""
    context = Context()
    if len(boxes) < 2:
        return context
    side = float(np.median([min(box[2:]) for box in boxes.values()]))
    scale = min(_SIDE / side, _MAX_SIDE / max(gray.shape), 4.0)
    smooth = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=smooth)
    nodes = {i: tuple(v * scale for v in box) for i, box in boxes.items()}
    ink = fine_ink(gray if is_paper(gray) else on_blank_paper(gray))
    printed = page_lines(ink, nodes.values())
    if _count_lines(printed) > _FEW_LINES:  # else they are the borders of lanes
        ink &= ~printed
    outside = ink.copy()
    for x, y, w, h in nodes.values():
        outside[max(int(y) - 3, 0) : int(y + h) + 4, max(int(x) - 3, 0) : int(x + w) + 4] = False
    chains = [chain.points for chain in find_chains(outside)]

    linked = {i for edge in edges for i in edge}
    flat = _lines(outside, [c[:, ::-1] for c in chains])
    upright = _lines(outside.T, chains)
    frames = _frames(flat, upright, nodes)
    frames += _legends(ink, nodes, linked)
    context.extra = {i for f in frames if f.kind == "key" for i in f.steps}
    frames = [f for f in frames if f.kind == "key" or not set(f.steps) <= context.extra]
    steps = {i: box for i, box in nodes.items() if i not in context.extra}
    sides = [f.box for f in frames]
    frames += _lanes(_not_sides(upright, sides, 0), _not_sides(flat, sides, 1), steps)
    context.frames = frames
    context.skips = _skips(outside, steps)
    notes = _notes(outside, steps, chains)
    if words:
        for frame in frames:
            frame.label = _title(gray, frame, nodes)
        context.notes = {i: _text(gray, region) for i, region in notes.items()}
        context.notes = {i: text for i, text in context.notes.items() if text}
    else:
        context.notes = {i: "" for i in notes}
    for frame in frames:
        frame.box = tuple(v / scale for v in frame.box)
    return context


def _count_lines(mask: np.ndarray) -> int:
    """Number of lines that run over the whole page, level or upright, the larger of the two."""
    counts = []
    for lines in (mask, mask.T):
        rows = lines.mean(axis=1) > 0.3
        counts.append(int((rows & ~np.roll(rows, 1)).sum()))
    return max(counts)


# -- Long lines ------------------------------------------------------------------------------


def _lines(ink: np.ndarray, chains: list[np.ndarray]) -> list[_Line]:
    """Level lines, whole or dashed. `chains` are rows of dashes as (across, along) points."""
    pieces = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, _PIECE), np.uint8))
    pieces = cv2.dilate(pieces, np.ones((3, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(pieces, connectivity=8)
    found = [
        _Line(y + h / 2, x, x + w, False)
        for x, y, w, h, _ in stats[1:count].tolist()
        if w >= 26 and h <= 2 * _LEAN
    ]
    for chain in chains:
        across, along = chain[:, 0], chain[:, 1]
        if np.ptp(along) >= 26 and np.ptp(across) <= max(_LEAN, 0.12 * np.ptp(along)):
            found.append(_Line(float(across.mean()), along.min(), along.max(), True))
    # An arrow that crosses a row of dashes hides some of them. It does not break a whole line.
    found.sort(key=lambda line: line.start)
    joined: list[_Line] = []
    for line in found:
        for i, other in enumerate(joined):
            gap = line.start - other.end
            hole = _HOLE if line.dashed or other.dashed else _PIECE
            if abs(line.at - other.at) <= _LEAN and -30 <= gap <= hole:
                long, short = other.end - other.start, line.end - line.start
                at = (other.at * long + line.at * short) / max(long + short, 1)
                dashed = other.dashed if long >= short else line.dashed
                joined[i] = _Line(at, other.start, max(other.end, line.end), dashed)
                break
        else:
            joined.append(line)
    return [line for line in joined if line.end - line.start >= _LONG]


def _inside(box: Box, frame: Box) -> bool:
    x, y = box[0] + box[2] / 2, box[1] + box[3] / 2
    return frame[0] < x < frame[0] + frame[2] and frame[1] < y < frame[1] + frame[3]


def _frames(flat: list[_Line], upright: list[_Line], nodes: dict[int, Box]) -> list[Frame]:
    """Closed frames around at least one step, that no step lies across."""
    found = []
    for top in flat:
        for bottom in flat:
            if bottom.at - top.at < 0.8 * _LONG:
                continue
            for left in upright:
                if not _meet(left, top, bottom):
                    continue
                for right in upright:
                    if right.at - left.at < _LONG or not _meet(right, top, bottom):
                        continue
                    if any(
                        abs(line.start - left.at) > _open(line, left)
                        or abs(line.end - right.at) > _open(line, right)
                        for line in (top, bottom)
                    ):
                        continue
                    box = (left.at, top.at, right.at - left.at, bottom.at - top.at)
                    steps = [i for i, node in nodes.items() if _inside(node, box)]
                    cut = [i for i, node in nodes.items() if _is_cut(node, box)]
                    if steps and not cut and len(steps) < len(nodes):
                        found.append(Frame("group", box, sorted(steps)))
    kept: list[Frame] = []
    for frame in sorted(found, key=lambda f: f.box[2] * f.box[3]):
        if all(frame.steps != other.steps for other in kept):
            kept.append(frame)
    return kept


def _not_sides(lines: list[_Line], frames: list[Box], across: int) -> list[_Line]:
    """The lines that are not a side of one of the frames."""
    sides = [at for f in frames for at in (f[across], f[across] + f[across + 2])]
    return [line for line in lines if all(abs(line.at - at) > _LEAN for at in sides)]


def _meet(line: _Line, top: _Line, bottom: _Line) -> bool:
    return abs(line.start - top.at) <= _open(line, top) and (
        abs(line.end - bottom.at) <= _open(line, bottom)
    )


def _open(a: _Line, b: _Line) -> float:
    return _OPEN_CORNER if a.dashed and b.dashed else _CORNER


def _is_cut(node: Box, frame: Box) -> bool:
    """True if a side of the frame runs through the node."""
    x, y, w, h = node
    fx, fy, fw, fh = frame
    overlaps = x < fx + fw and fx < x + w and y < fy + fh and fy < y + h
    within = x >= fx - 4 and y >= fy - 4 and x + w <= fx + fw + 4 and y + h <= fy + fh + 4
    return overlaps and not within


def _legends(ink: np.ndarray, nodes: dict[int, Box], linked: set[int]) -> list[Frame]:
    """Boxes apart from the arrows that hold a small sample of a symbol next to its meaning."""
    if len(linked) < 2:
        return []
    height, width = ink.shape
    empty = (~ink).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(empty, connectivity=4)
    regions = [
        (x, y, w, h)
        for x, y, w, h, area in stats[1:count].tolist()
        if w < 0.9 * width and h < 0.95 * height and area > 60
    ]
    found = []
    for x, y, w, h in regions:
        if w < 1.2 * _SIDE or h < 0.7 * _SIDE or max(w, h) > _LEGEND:
            continue
        if x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        frame = (x - 2, y - 2, w + 4, h + 4)
        inner = [i for i, node in nodes.items() if _inside(node, frame)]
        if linked & set(inner) or len(inner) > 6:
            continue
        samples = [
            r
            for r in regions
            if 0.12 * w > r[0] - x - w / 2 and r[0] > x + 3 and r[1] > y + 3
            and r[0] + r[2] < x + w - 3 and r[1] + r[3] < y + h - 3
            and 14 <= r[2] <= 0.4 * w and 9 <= r[3] <= 0.6 * h
        ]  # fmt: skip
        samples = [r for r in samples if _has_corners(ink, r)]
        if samples and len(samples) <= 8:
            found.append(Frame("key", frame, sorted(inner)))
    kept: list[Frame] = []
    for frame in sorted(found, key=lambda f: -f.box[2] * f.box[3]):
        if not any(_inside(frame.box, other.box) for other in kept):
            kept.append(frame)
    return kept


def _has_corners(ink: np.ndarray, region: tuple[int, int, int, int]) -> bool:
    """True for a small drawn shape. Closed letters are round, and much smaller."""
    x, y, w, h = region
    rim = ink[max(y - 3, 0) : y + h + 3, max(x - 3, 0) : x + w + 3]
    level = max(rim[:4].any(axis=0).mean(), rim[-4:].any(axis=0).mean())
    return w >= 18 and level > 0.75 and rim[4:-4, 6:-6].mean() < 0.3


def _lanes(upright: list[_Line], flat: list[_Line], nodes: dict[int, Box]) -> list[Frame]:
    """Strips between long parallel lines, with steps in at least two of them."""
    best: list[Frame] = []
    if len(nodes) < 2:
        return best
    boxes = np.array(list(nodes.values()))
    low, high = boxes[:, :2].min(axis=0), (boxes[:, :2] + boxes[:, 2:]).max(axis=0)
    for lines, across in ((upright, 0), (flat, 1)):
        along = 1 - across
        near, far = boxes[:, across], boxes[:, across] + boxes[:, across + 2]
        whole = [
            line
            for line in lines
            if line.start <= low[along] + _SHORT and line.end >= high[along] - _SHORT
        ]
        long = sorted(line.at for line in whole)
        borders = [at for i, at in enumerate(long) if i == 0 or at - long[i - 1] > 0.6 * _SIDE]
        borders = [
            at
            for at in borders
            if not ((near + 5 < at) & (at < far - 5)).any()  # runs through a step
        ]
        if not borders:
            continue
        chosen = [line for line in whole if any(abs(line.at - at) < 1 for at in borders)]
        start = min(min(line.start for line in chosen), low[along])
        end = max(max(line.end for line in chosen), high[along])
        if low[across] < borders[0]:
            borders.insert(0, low[across] - 30)
        if high[across] > borders[-1]:
            borders.append(high[across] + 30)
        lanes = []
        for left, right in zip(borders, borders[1:], strict=False):
            box = (left, start, right - left, end - start)
            box = box if across == 0 else (start, left, end - start, right - left)
            steps = sorted(i for i, node in nodes.items() if _inside(node, box))
            if steps:
                lanes.append(Frame("lane", box, steps))
        if len(lanes) >= 2 and len(lanes) > len(best):
            best = lanes
    return best


# -- Small marks -----------------------------------------------------------------------------


def _notes(ink: np.ndarray, nodes: dict[int, Box], chains: list[np.ndarray]) -> dict[int, Box]:
    """{node: region with the text of its note}. A note is text beside an open bracket."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    found: dict[int, Box] = {}
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (_TICK[0] <= w <= _TICK[1] and _BRACKET[0] <= h <= _BRACKET[1] and h >= 2 * w):
            continue
        part = labels[y : y + h, x : x + w] == i
        rim = max(w // 2, 3)
        left, right = part[:, :rim].any(axis=1).mean(), part[:, -rim:].any(axis=1).mean()
        ends = max(h // 7, 4)
        top, bottom = part[:ends].any(axis=0).mean(), part[-ends:].any(axis=0).mean()
        middle = part[ends:-ends]
        if min(top, bottom) < 0.6 or max(left, right) < 0.9 or min(left, right) > 0.45:
            continue
        if middle.any(axis=0).mean() > 0.6:
            continue
        opens_right = left > right
        reach = 4.5 * _SIDE
        start = x + w if opens_right else x - reach
        region = (start, y - 6, reach, h + 12)
        region = _until_node(region, nodes, opens_right)
        owner = _owner((x, y, w, h), region, nodes, chains)
        if owner is not None and region[2] > 20:
            leader = [c for c in chains if _crosses(region, c)]
            for chain in leader:  # the text ends where the dashed line begins
                low, high = chain[:, 0].min() - 4, chain[:, 0].max() + 4
                rx, ry, rw, rh = region
                if low > rx + 24 and opens_right:
                    region = (rx, ry, low - rx, rh)
                elif high < rx + rw - 24 and not opens_right:
                    region = (high, ry, rx + rw - high, rh)
            found.setdefault(owner, region)
    return found


def _until_node(region: Box, nodes: dict[int, Box], opens_right: bool) -> Box:
    x, y, w, h = region
    for nx, ny, nw, nh in nodes.values():
        if ny < y + h and y < ny + nh:
            if opens_right and x - 4 <= nx < x + w:
                w = nx - 2 - x
            elif not opens_right and x < nx + nw <= x + w + 4:
                x, w = nx + nw + 2, x + w - nx - nw - 2
    return (x, y, w, h)


def _crosses(region: Box, chain: np.ndarray) -> bool:
    x, y, w, h = region
    inside = (chain[:, 0] > x) & (chain[:, 0] < x + w) & (chain[:, 1] > y) & (chain[:, 1] < y + h)
    return bool(inside.sum() >= 2)


def _distance(point, box: Box) -> float:
    x, y, w, h = box
    return float(
        np.hypot(max(x - point[0], point[0] - x - w, 0), max(y - point[1], point[1] - y - h, 0))
    )


def _owner(
    bracket: tuple[int, int, int, int], text: Box, nodes: dict[int, Box], chains: list[np.ndarray]
) -> int | None:
    """The step a note belongs to: where its dashed line ends, or else the nearest one."""
    x, y, w, h = bracket
    middle = (x + w / 2, y + h / 2)
    for chain in chains:
        for near, far in ((0, -1), (-1, 0)):
            start = chain[near]
            level = abs(start[1] - middle[1]) < 0.6 * h
            touches = _distance(start, (x, y, w, h)) < 20 or (level and _distance(start, text) < 24)
            if touches:
                node = min(nodes, key=lambda i: _distance(chain[far], nodes[i]))
                if _distance(chain[far], nodes[node]) < 26:
                    return node
    node = min(nodes, key=lambda i: _distance(middle, nodes[i]))
    return node if _distance(middle, nodes[node]) < 3.2 * _SIDE else None


def _skips(ink: np.ndarray, nodes: dict[int, Box]) -> list[tuple[int, int]]:
    """Pairs of steps with three dots between them, in reading order."""
    count, _, stats, middles = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    dots = [
        middles[i]
        for i in range(1, count)
        if _DOT[0] <= max(stats[i][2:4]) <= _DOT[1]
        and max(stats[i][2:4]) <= 1.5 * min(stats[i][2:4])
        and stats[i][4] > 0.6 * stats[i][2] * stats[i][3]
    ]
    found = []
    for across in (0, 1):  # dots above each other, then side by side
        along = 1 - across
        for first in dots:
            row = [d for d in dots if abs(d[across] - first[across]) < 4]
            row = sorted(d[along] for d in row if 0 <= d[along] - first[along] < 80)
            if len(row) != 3 or not 5 < row[1] - row[0] < 36:
                continue
            gap = row[1] - row[0]
            if abs((row[2] - row[1]) - gap) > 0.35 * gap:
                continue
            # With more dots beside them they are the grid of a drawing program.
            if any(
                abs(d[along] - row[1]) < 4 and 4 <= abs(d[across] - first[across]) < 1.4 * gap
                for d in dots
            ):
                continue
            before = _next(nodes, first[across], row[0], across, -1)
            after = _next(nodes, first[across], row[2], across, 1)
            if before is not None and after is not None and before != after:
                found.append((before, after))
    return sorted(set(found))


def _next(nodes: dict[int, Box], at: float, start: float, across: int, way: int) -> int | None:
    """The nearest step in line with the dots, within two heights of a node."""
    along, best = 1 - across, None
    for i, box in nodes.items():
        if box[across] - 4 <= at <= box[across] + box[across + 2] + 4:
            edge = box[along] if way > 0 else box[along] + box[along + 2]
            gap = way * (edge - start)
            if 0 <= gap <= 2 * _SIDE and (best is None or gap < best[0]):
                best = (gap, i)
    return None if best is None else best[1]


# -- Words -----------------------------------------------------------------------------------


def _text(gray: np.ndarray, region: Box) -> str:
    x, y, w, h = (int(round(v)) for v in region)
    crop = gray[max(y, 0) : y + h, max(x, 0) : x + w]
    return read_words(crop, _SIDE)


def _title(gray: np.ndarray, frame: Frame, nodes: dict[int, Box]) -> str:
    """The name of a frame: a line of text in it, above its steps, or right beside it."""
    x, y, w, h = frame.box
    if frame.kind == "key":
        return _text(gray, (x + 5, y + 5, w - 10, h - 10))
    inner = [nodes[i] for i in frame.steps]
    top = min(box[1] for box in inner)
    left = min(box[0] for box in inner)
    if frame.kind == "lane" and w > h:
        return _text(gray, (x + 4, y + 4, left - x - 8, h - 8)) if left - x > 30 else ""
    places = [(x + 4, y + 4, w - 8, top - y - 8)] if top - y > 22 else []
    if frame.kind == "lane":  # the title may start above the lines
        places = [(x + 6, y - 0.6 * _SIDE, w - 12, top - y + 0.6 * _SIDE - 4)]
    else:
        places += [
            (x, y - 0.5 * _SIDE, w, 0.5 * _SIDE - 5),
            (x + w + 6, y - 6, 2.2 * _SIDE, 1.6 * _SIDE),
        ]
    for place in places:
        blocked = any(
            place[0] < b[0] + b[2]
            and b[0] < place[0] + place[2]
            and place[1] < b[1] + b[3]
            and b[1] < place[1] + place[3]
            for b in nodes.values()
        )
        text = "" if blocked else _text(gray, place)
        # Bits of an arrow into the frame can look like a letter or two.
        if sum(c.isalnum() for c in text) >= (3 if frame.kind == "group" else 2):
            return text
    return ""
