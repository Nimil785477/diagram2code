# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Trace connectors that bend, so elbow and curved arrows count as edge evidence.

A straight-line check misses any connector that turns. Here the boxes are masked out, and the
ink that remains is followed from box to box. The place where a connector meets a box is a
"port". Ports already explained by a straight arrow are left alone.

Uses node boxes and pixels only, never reference edges.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import combinations
from typing import NamedTuple

import cv2
import numpy as np

from .arrowhead import depth_inside, head_score, thick_head_score

Box = tuple[float, float, float, float]

PORT_MARGIN = 5  # px between a box border and the ring where ports are read
_LESS = 0.3  # how much the usual look at an arrowhead counts on a thick line
_SHORT_OF = 5  # px that an arrowhead may end before the box
HEAD_SHARE = 0.4  # how clear an arrowhead must be, next to the clearest on the same connector
BOTH_ENDS = 0.85  # the same for a line with two ends, where one arrowhead is the rule
NO_HEAD = 0.5  # typical clearness of the ends of lines, below which a chart has no arrowheads
_NOTHING = 0.15  # typical clearness below which there are none in any case
_ALIKE = 5.0  # times one end of a line is clearer than the other, where there may be some
_UNSEEN = 0.02  # the same for a single line in a chart where others have arrowheads
_DIAMOND_TIP = 0.4  # what the tip of a diamond looks like, where a line without a head leaves it
_TIE = 2.0  # contrast of the two ends of a short line that says nothing
_CLEAR_HEAD = 0.75  # and where three or more lines meet
_SURE_HEAD = 0.8  # for one line in a chart that seems to have no arrowheads
_LONE_HEAD = 0.05  # where only one end of such lines looks like an arrowhead at all
FAINT_HEAD = 0.005  # below this no end of a connector looks like an arrowhead

_PEN_LIFT = 7  # px between a line and its arrowhead, or two parts of a line, drawn by hand
_WING_GAP = 10.0  # px between the line and the wings of an open arrowhead
_WING_AREA = 40  # px of ink in one wing, at most
_MIN_INK = 24  # px of ink in such a line, at least
_MIN_CONNECTOR = 14  # px, shortest line that can join two boxes without touching them
_MIN_REACH, _MAX_REACH = 14.0, 26.0  # px a connector may stop short of a box
_MIN_STUB = 6  # px, length of what a label leaves of a line, at least
_MIN_THIN = 12  # px, length of a thin line that is more than a wing
_SOME_HEAD = 0.12  # clearness of a small arrowhead where the other end has none
_MIN_HALF = (5.0, 9.0)  # px, shortest part that a label leaves of a line, printed and by hand
_MAX_GAP = 72.0  # px a label may hide
_WORD_SPACE = 8  # px between a word on a line and what is left of the line, at most
_LETTER, _LETTER_SPACE = (5, 30), 9  # px, height of a letter and width of a space
_DENSE = 1.35  # ink of a word next to that of a line as long, at least
_TWICE = 0.65  # how clear the head of a second arrow between two boxes is, at least
_CUT_SHARE = 0.6  # how clear a head is at the start of a line cut by a word, at most
_MAX_TOUCH = 20  # px of a box side one line end can take up
_STEP = 3.0
_LOOK = 7.0  # ink needed ahead to keep going
_TURN_LOOK = 12.0  # ink needed to count as a new direction at a corner or junction
_MAX_TURNS = 5
_MAX_STEPS = 1500
_MAX_ALL_STEPS = 8000  # for a whole picture. Only cluttered photos come near this
_GENTLE = tuple(math.radians(a) for a in (0, 8, -8, 16, -16, 26, -26, 38, -38))
_SHARP = tuple(math.radians(a) for a in (60, -60, 75, -75, 90, -90, 105, -105, 120, -120))


# What the two ends of a line look like, (start, end), as `_enters` says
_STARTS = ((False, True), (False, None), (None, True))


@dataclass(frozen=True)
class Port:
    box: int
    point: np.ndarray
    component: int
    head: float


class ThickLines(NamedTuple):
    """The ink of a chart with thick lines at a size where their arrowheads can be seen."""

    ink: np.ndarray
    zoom: float  # next to the ink that lines are followed in
    width: float  # px, of a line


def _center(box: Box) -> np.ndarray:
    return np.array([box[0] + box[2] / 2.0, box[1] + box[3] / 2.0])


def _outward(box: Box, point: np.ndarray) -> np.ndarray:
    """Unit normal of the box side nearest to a point on the ring."""
    x, y, w, h = box
    gaps = {
        (-1.0, 0.0): x - point[0],
        (1.0, 0.0): point[0] - (x + w),
        (0.0, -1.0): y - point[1],
        (0.0, 1.0): point[1] - (y + h),
    }
    return np.array(max(gaps, key=lambda k: gaps[k]))


def _rotate(v: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _far_end(line: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The point of a line that is the longest way from another one, and how the line gets there."""
    ys, xs = np.nonzero(line)
    first = int(np.hypot(xs - start[0], ys - start[1]).argmin())
    left = np.pad(line, 1).astype(np.uint8)
    wave = np.zeros_like(left)
    wave[ys[first] + 1, xs[first] + 1] = 1
    kernel = np.ones((3, 3), np.uint8)
    waves = []
    while wave.any():
        ys, xs = np.nonzero(wave)
        waves.append(np.array([xs.mean() - 1.0, ys.mean() - 1.0]))
        left[wave > 0] = 0
        wave = cv2.dilate(wave, kernel) & left
    course = waves[-1] - waves[max(len(waves) - 11, 0)]
    return waves[-1], course / max(float(np.hypot(*course)), 1e-9)


class ConnectorTracer:
    def __init__(
        self,
        ink: np.ndarray,
        boxes: list[Box],
        *,
        read_heads: bool = True,
        by_hand: bool = False,
        thick: ThickLines | None = None,
    ) -> None:
        self._thick = thick
        self._read_heads = read_heads
        self.no_heads = False  # set by `read_flow`
        self._cut: set[tuple[int, int]] = set()  # set by `links`
        self._axis = 1  # 1 for a chart that runs down, 0 for one that runs to the right
        self._way = 1.0  # -1 for one that runs up, or to the left
        self._by_hand = by_hand
        self._steps = 0
        self._boxes = boxes
        self._ink = ink
        height, width = ink.shape
        outside = ink.astype(np.uint8)
        for x, y, w, h in boxes:
            x0, y0 = max(0, round(x) - PORT_MARGIN + 1), max(0, round(y) - PORT_MARGIN + 1)
            x1, y1 = round(x + w) + PORT_MARGIN, round(y + h) + PORT_MARGIN
            outside[y0 : max(y1, 0), x0 : max(x1, 0)] = 0
        joined = outside
        if by_hand:  # an arrowhead is often not attached to its line
            lifted = np.ones((_PEN_LIFT + 1, _PEN_LIFT + 1), np.uint8)
            joined = cv2.morphologyEx(outside, cv2.MORPH_CLOSE, lifted)
        # Tolerate one-pixel centring errors while following a line.
        self._wide = cv2.dilate(joined, np.ones((3, 3), np.uint8)) > 0
        self._size = (width, height)
        _, self._labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        self._areas = stats[:, cv2.CC_STAT_AREA]
        self._bounds = stats[:, :4]
        self._outside = joined
        self.ports = self._find_ports()
        self.ports += self._find_loose_ends()
        self._drop_near_misses()

    def _find_ports(self) -> list[Port]:
        ports: list[Port] = []
        width, height = self._size
        for index, box in enumerate(self._boxes):
            x, y, w, h = box
            x0, y0 = round(x) - PORT_MARGIN - 1, round(y) - PORT_MARGIN - 1
            x1, y1 = round(x + w) + PORT_MARGIN + 2, round(y + h) + PORT_MARGIN + 2
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)
            if cx0 >= cx1 or cy0 >= cy1:
                continue
            window = self._outside[cy0:cy1, cx0:cx1]
            count, labels = cv2.connectedComponents(window, connectivity=8)
            touches = []
            for label in range(1, count):
                ys, xs = np.nonzero(labels == label)
                if max(np.ptp(xs), np.ptp(ys)) > _MAX_TOUCH:  # a line that runs along the box
                    continue
                point = np.array([xs.mean() + cx0, ys.mean() + cy0])
                touches.append((point, int(self._labels[ys[0] + cy0, xs[0] + cx0])))
            for point, component in self._drop_wings(touches):
                head = self._port_head(index, point, component)
                ports.append(Port(index, point, component, head))
        return ports

    def _drop_near_misses(self) -> None:
        """Forget ports of lines that join other boxes and only pass the empty corner of one."""
        joined: dict[int, set[int]] = {}
        for port in self.ports:
            joined.setdefault(port.component, set()).add(port.box)
        self.ports = [
            port
            for port in self.ports
            if len(joined[port.component]) < 3 or self._reaches_box(port)
        ]

    def _reaches_box(self, port: Port) -> bool:
        x, y, w, h = self._boxes[port.box]
        at_x = min(max(port.point[0], x + 2), x + w - 2)
        at_y = min(max(port.point[1], y + 2), y + h - 2)
        return self._ink_near(at_x, at_y, 4)

    def _find_loose_ends(self) -> list[Port]:
        """Ports for connectors that stop just short of a box."""
        taken = {(port.box, port.component) for port in self.ports}
        attached = {component for _, component in taken}
        found: list[Port] = []
        for component in range(1, len(self._areas)):
            x, y, w, h = (int(v) for v in self._bounds[component])
            if self._areas[component] < _MIN_INK or max(w, h) < _MIN_CONNECTOR:
                continue
            ys, xs = np.nonzero(self._labels[y : y + h, x : x + w] == component)
            pixels = np.stack([xs + x, ys + y], axis=1).astype(float)
            for index, box in enumerate(self._boxes):
                if (index, component) not in taken:
                    # An arrow that floats between boxes may leave a wide gap on both sides.
                    side = min(box[2], box[3])
                    reach = min(max(_MIN_REACH, 0.35 * side), _MAX_REACH)
                    if component not in attached:
                        reach = max(reach, 0.8 * side)
                    port = self._loose_end(index, component, pixels, reach)
                    if port is not None:
                        found.append(port)
        return found

    def _loose_end(
        self,
        index: int,
        component: int,
        pixels: np.ndarray,
        reach: float,
    ) -> Port | None:
        box = self._boxes[index]
        x, y, w, h = box
        away = np.hypot(
            np.maximum(np.maximum(x - pixels[:, 0], pixels[:, 0] - x - w), 0.0),
            np.maximum(np.maximum(y - pixels[:, 1], pixels[:, 1] - y - h), 0.0),
        )
        if away.min() > reach:
            return None
        point = pixels[away <= away.min() + 1.0].mean(axis=0)
        offset = pixels - point
        distance = np.hypot(offset[:, 0], offset[:, 1])
        nearby = offset[(distance > 9.0) & (distance < 24.0)]
        if not len(nearby):
            return None
        heading = -nearby.mean(axis=0)
        norm = float(np.hypot(*heading))
        if norm < 9.0:  # the line runs past the box instead of ending there
            return None
        heading = heading / norm
        ahead = point + np.arange(0.0, reach + 8.0)[:, None] * heading
        half = np.array([w, h]) / 2.0 + 2.0
        if not (np.abs(ahead - _center(box)) <= half).all(axis=1).any():
            return None
        head = 0.0
        if self._read_heads:
            head = head_score(self._ink, point, -heading, -8, 2, by_hand=self._by_hand)
        return Port(index, point, component, head)

    def _drop_wings(self, touches: list[tuple[np.ndarray, int]]) -> list[tuple[np.ndarray, int]]:
        """Ignore short strokes beside a line: the wings of an open arrowhead."""

        def is_wing(point: np.ndarray, component: int) -> bool:
            return self._areas[component] <= _WING_AREA and any(
                self._areas[other] > _WING_AREA
                and float(np.hypot(*(point - neighbour))) <= _WING_GAP
                for neighbour, other in touches
            )

        return [touch for touch in touches if not is_wing(*touch)]

    def _port_head(self, index: int, point: np.ndarray, component: int) -> float:
        if not self._read_heads:
            return 0.0
        # In ovals and diamonds the outline lies well inside the bounding box.
        depth = depth_inside(self._boxes[index], point)
        heading = self.heading(index, point, component)
        first = 0 if self._by_hand else -_SHORT_OF
        found = head_score(self._ink, point, heading, first, depth, by_hand=self._by_hand)
        if self._thick is None:
            return found
        fine, zoom, width = self._thick
        way = point + np.arange(2.0, 16.0)[:, None] * heading
        # Straight on from the box, unless the line comes in at a slant.
        slants = all(self._ink_near(*p, 1) for p in way)
        outward = heading if slants else _outward(self._boxes[index], point)
        seen = thick_head_score(fine, point * zoom, outward, width, min(depth, 20) * zoom)
        # The usual look still counts a little, for a line where the other finds no head at all.
        return found if seen is None else max(seen, _LESS * found)

    def heading(self, index: int, point: np.ndarray, component: int) -> np.ndarray:
        """Unit direction in which a line leaves a box, read past where an arrowhead would be."""
        outward = _outward(self._boxes[index], point)
        px, py, reach = int(point[0]), int(point[1]), 26
        x0, y0 = max(px - reach, 0), max(py - reach, 0)
        window = self._labels[y0 : py + reach + 1, x0 : px + reach + 1]
        ys, xs = np.nonzero(window == component)
        offset = np.stack([xs + x0 - point[0], ys + y0 - point[1]], axis=1)
        distance = np.hypot(offset[:, 0], offset[:, 1])
        ahead = offset @ outward > -0.2 * distance
        for low, high in ((14, 24), (8, 16), (3, 12)):
            part = offset[(distance > low) & (distance < high) & ahead]
            if len(part) >= 4:
                mean = part.mean(axis=0)
                norm = float(np.hypot(*mean))
                if norm > 0.5 * low:
                    return mean / norm
        return outward

    def clearness(self) -> float:
        """How clear the arrowhead of a typical line between boxes is, or 1 without lines."""
        heads = [max(ends) for ends in self._heads_of_lines()]
        return float(np.median(heads)) if heads else 1.0

    def unlikeness(self) -> float:
        """How much clearer the arrowhead of a line is than what its other ends look like."""
        gaps = [max(ends) - sorted(ends)[-2] for ends in self._heads_of_lines()]
        return float(np.mean(gaps)) if gaps else 0.0

    def _heads_of_lines(self) -> list[list[float]]:
        """For each line between boxes, how much it looks like an arrowhead at each of them."""
        lines: dict[int, dict[int, float]] = {}
        for port in self.ports:
            ends = lines.setdefault(port.component, {})
            ends[port.box] = max(ends.get(port.box, 0.0), port.head)
        return [list(ends.values()) for ends in lines.values() if len(ends) > 1]

    def read_flow(self) -> bool:
        """
        In a chart without arrowheads, set `head` of every port from where it lies.

        Lines leave a box at its foot and enter the next one at its top. A diamond is entered at
        its top and left everywhere else. False, and nothing changes, if there are arrowheads.
        """
        members: dict[int, list[int]] = {}
        for i, port in enumerate(self.ports):
            members.setdefault(port.component, []).append(i)
        joins = [m for m in members.values() if len({self.ports[i].box for i in m}) > 1]
        clear = [max(self.ports[i].head for i in m) for m in joins]
        self.no_heads = bool(clear) and self._looks_headless(joins, float(np.median(clear)))
        if not self.no_heads:
            # Lines whose arrowhead cannot be made out, in a chart where the others have one.
            if not joins:
                return False
            self._axis = self._usual_axis(joins)
            self._way = self._usual_way(joins)
            # Where most heads are beyond doubt, a faint one at the tip of a diamond is none.
            sure = np.mean([best >= _SURE_HEAD for best in clear]) > 0.6
            joins = [
                m
                for m, best in zip(joins, clear, strict=True)
                if self._is_unclear(m, best)
                or sure
                and best < _DIAMOND_TIP
                and (self._is_tip(m) or self._contrast(m) < _ALIKE)
            ]
            if self._by_hand or not joins:
                return False
        middles = np.array([_center(box) for box in self._boxes])
        if self.no_heads:
            self._axis = self._usual_axis(joins)
        axis = self._axis
        self._way = self._usual_way(members.values()) if not self.no_heads else 1.0
        middles[:, axis] *= self._way  # a chart that runs up still runs to the right
        plain = sum(self._is_plain(m) for m in joins) if self.no_heads else 0
        for m in joins:
            enters = {}
            for i in m:
                goes_in = self._enters(self.ports[i])
                if goes_in is not None:
                    enters[i] = goes_in
            free = [i for i in m if i not in enters]
            if free and (len(set(enters.values())) == 1 or len(free) == len(m)):
                # At the side of a box a line may start or end. It mostly runs down, or across.
                known = [enters[i] for i in m if i in enters]
                if known:
                    enters.update(dict.fromkeys(free, not known[0]))
                else:
                    order = [(*middles[self.ports[i].box][[axis, 1 - axis]], i) for i in free]
                    if np.ptp([o[0] for o in order]) < 0.5 * min(
                        self._boxes[self.ports[free[0]].box][2:]
                    ):
                        order = [(o[1], o[0], o[2]) for o in order]
                    enters.update({o[2]: o != min(order) for o in order})
            top = max(self.ports[i].head for i in m)
            for i in free:  # where others end, one that looks nothing like a head leads there
                enters.setdefault(i, self.no_heads or self.ports[i].head >= 0.5 * top)
            if len(set(enters.values())) == 1:  # two feet or two tops: the first one starts
                # Of two diamonds it is the one that has fewer other ways out.
                first = min(
                    m,
                    key=lambda i: (
                        self._ways_out(self.ports[i].box) if len(m) == 2 else 0,
                        *middles[self.ports[i].box][[axis, 1 - axis]],
                    ),
                )
                enters = {i: i != first for i in m}
            if plain > 1 and self._is_plain(m):  # hardly any heads, but this is one
                enters = {i: self.ports[i].head >= _SURE_HEAD for i in m}
            for i, goes_in in enters.items():
                self.ports[i] = replace(self.ports[i], head=float(goes_in))
        return self.no_heads

    def _usual_axis(self, lines: list[list[int]]) -> int:
        touched = [
            _outward(self._boxes[self.ports[i].box], self.ports[i].point) for m in lines for i in m
        ]
        return int(np.mean([side[1] != 0.0 for side in touched]) >= 0.5)

    def _usual_way(self, lines: Iterable[list[int]]) -> float:
        """-1.0 if most arrows with a clear head run up, or to the left. Otherwise 1.0."""
        ways = []
        for m in lines:
            if len(m) != 2 or self._contrast(m) < _ALIKE:
                continue
            tail, head = sorted((self.ports[i] for i in m), key=lambda port: port.head)
            along = (_center(self._boxes[head.box]) - _center(self._boxes[tail.box]))[self._axis]
            if head.head >= NO_HEAD and abs(along) > 8.0:
                ways.append(along > 0)
        return -1.0 if len(ways) >= 3 and np.mean(ways) < 0.3 else 1.0

    def _ways_out(self, box: int) -> int:
        """Lines that leave a diamond, 0 for other boxes."""
        if not self._is_diamond(self._boxes[box]):
            return 0
        found = {p.component for p in self.ports if p.box == box and self._enters(p) is False}
        return sum(self._areas[component] > _WING_AREA for component in found)

    def _enters(self, port: Port) -> bool | None:
        """True if a line enters a box here, False if it leaves, None if both are likely."""
        side = self._way * _outward(self._boxes[port.box], port.point)[self._axis]
        if side != 0.0:
            return bool(side < 0)
        return False if self._is_diamond(self._boxes[port.box]) else None

    def _is_diamond(self, box: Box) -> bool:
        """True if lines join the middles of the sides and the corners of the box are blank."""
        x, y, w, h = box
        t = np.linspace(0.12, 0.88, 14)
        share, blank = [], []
        for a, b in (
            ((0.5, 0), (1, 0.5)),
            ((1, 0.5), (0.5, 1)),
            ((0.5, 1), (0, 0.5)),
            ((0, 0.5), (0.5, 0)),
        ):
            xs, ys = x + w * (a[0] + (b[0] - a[0]) * t), y + h * (a[1] + (b[1] - a[1]) * t)
            near = [
                self._ink_near(px, py, 0.07 * min(w, h) + 1) for px, py in zip(xs, ys, strict=True)
            ]
            share.append(np.mean(near))
        for cx, cy in ((0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)):
            blank.append(not self._ink_near(x + cx * w, y + cy * h, 0.06 * min(w, h)))
        return float(np.mean(share)) > 0.75 and sum(blank) >= 3

    def _ink_near(self, x: float, y: float, reach: float) -> bool:
        r = max(int(round(reach)), 1)
        px, py = int(round(x)), int(round(y))
        return bool(self._ink[max(py - r, 0) : py + r + 1, max(px - r, 0) : px + r + 1].any())

    def explained_ports(self, straight_pairs: list[tuple[int, int]]) -> set[int]:
        """Ports that lie on a straight arrow between two boxes."""
        return {i for a, b in straight_pairs for i in self._ports_between(a, b)}

    def heads_between(self, a: int, b: int) -> tuple[float, float]:
        """Arrowhead match at box b and at box a, read where a straight arrow meets them."""
        best = {a: 0.0, b: 0.0}
        for i in self._ports_between(a, b):
            port = self.ports[i]
            best[port.box] = max(best[port.box], port.head)
        return best[b], best[a]

    def _looks_headless(self, joins: list[list[int]], clear: float) -> bool:
        """True if ends of lines look like nothing, or like little and both ends alike."""
        if clear < _NOTHING or clear >= NO_HEAD:
            return clear < NO_HEAD
        ratios = [self._contrast(m) for m in joins if len({self.ports[i].box for i in m}) == 2]
        return not ratios or float(np.median(ratios)) < _ALIKE

    def _contrast(self, members: list[int]) -> float:
        """How many times one end of a line looks more like an arrowhead than the other."""
        best: dict[int, float] = {}
        for i in members:
            port = self.ports[i]
            best[port.box] = max(best.get(port.box, 1e-3), port.head)
        return max(best.values()) / min(best.values())

    def _is_plain(self, members: list[int]) -> bool:
        """True if one end of a line is an arrowhead beyond doubt and the other is not."""
        heads = sorted(self.ports[i].head for i in members)
        return len(members) == 2 and heads[1] >= _SURE_HEAD and heads[0] <= 1.0 - _SURE_HEAD

    def _is_unclear(self, members: list[int], clearest: float) -> bool:
        """True if the arrowhead of one connector cannot be made out."""
        boxes = {self.ports[i].box for i in members}
        if len(boxes) > 2:
            ends = [[self.ports[i].head for i in members if self.ports[i].box == b] for b in boxes]
            best = sorted(max(heads) for heads in ends)
            first = self.ports[max(members, key=lambda i: self.ports[i].head)]
            is_alone = best[-1] >= _LONE_HEAD and best[-1] >= _ALIKE * best[-2]
            is_first = not self._by_hand and best[-1] >= max(NO_HEAD, 1.5 * best[-2])
            if (is_alone or is_first) and self._enters(first) is not False:
                return False  # small, but no other end has one
            return clearest < _CLEAR_HEAD  # lines that meet just before a box leave no room for it
        return clearest < _UNSEEN or clearest < NO_HEAD and self._contrast(members) < _TIE

    def _is_tip(self, members: list[int]) -> bool:
        """True if the end of a line that looks most like an arrowhead lies at a diamond."""
        first = self.ports[max(members, key=lambda i: self.ports[i].head)]
        return len(members) == 2 and self._is_diamond(self._boxes[first.box])

    def flow_between(self, a: int, b: int) -> tuple[float, float]:
        """The same in a chart without arrowheads: 1.0 at the box that comes second."""
        ends = {a: None, b: None}
        for i in self._ports_between(a, b):
            ends[self.ports[i].box] = self._enters(self.ports[i])
        if (ends[a], ends[b]) in _STARTS:
            return 1.0, 0.0
        if (ends[b], ends[a]) in _STARTS:
            return 0.0, 1.0
        return self.order(a, b)

    def order(self, a: int, b: int) -> tuple[float, float]:
        """The same by where the boxes lie: most charts run down, or to the right."""
        first, second = _center(self._boxes[a]), _center(self._boxes[b])
        along = second - first
        along[self._axis] *= self._way
        ahead = along[self._axis] if abs(along[self._axis]) > 8.0 else along[1 - self._axis]
        return (1.0, 0.0) if ahead >= 0 else (0.0, 1.0)

    def _ports_between(self, a: int, b: int) -> set[int]:
        between: set[int] = set()
        beside: list[int] = []
        if a != b:
            start, end = _center(self._boxes[a]), _center(self._boxes[b])
            direction = (end - start) / max(float(np.hypot(*(end - start))), 1e-9)
            for i, port in enumerate(self.ports):
                if port.box not in (a, b):
                    continue
                offset = port.point - start
                away = abs(offset[0] * direction[1] - offset[1] * direction[0])
                along = float((port.point - _center(self._boxes[port.box])) @ direction)
                facing = along > 0 if port.box == a else along < 0
                if away <= 6.0 and facing:
                    between.add(i)
                elif away <= 14.0 and facing:
                    beside.append(i)
            # The two wings of an open arrowhead may touch a box on both sides of the line.
            met = {self.ports[i].box for i in between}
            lines = {self.ports[i].component for i in between}
            between |= {
                i
                for i in beside
                if self.ports[i].box not in met and self.ports[i].component in lines
            }
        return between

    def links(
        self, straight_pairs: list[tuple[int, int]]
    ) -> tuple[dict[tuple[int, int], float], set[tuple[int, int]]]:
        """
        Return (links, spurious).

        links: directed (source box, target box) -> how clear the arrowhead is, next to the
        clearest one on the same connector.
        spurious: straight pairs that are really the shared trunk of a bent connector, such as
        the line between two targets of one fan-out.
        """
        explained = self.explained_ports(straight_pairs)
        by_component: dict[int, list[int]] = {}
        for i, port in enumerate(self.ports):
            by_component.setdefault(port.component, []).append(i)

        found: dict[tuple[int, int], float] = {}
        spurious: set[tuple[int, int]] = set()

        roles: dict[int, tuple[list[int], list[int]]] = {}  # ports with and without a head
        words = self._words(by_component)
        for component, members in by_component.items():
            if self._is_letter(component, members) or component in words:
                continue
            if explained.issuperset(members):
                best = max(self.ports[i].head for i in members)
                heads = [i for i in members if self.ports[i].head == best]
                roles[component] = heads, [i for i in members if i not in heads]
                continue
            # A connector has an arrowhead somewhere. If none is clear, the clearest end counts.
            clearest = max(self.ports[i].head for i in members)
            if clearest < FAINT_HEAD:
                continue
            share = {i: self.ports[i].head / clearest for i in members}
            needed = BOTH_ENDS if len(members) == 2 else HEAD_SHARE
            ends_at = {self.ports[i].box for i in members}
            if (
                len(members) == len(ends_at) == 3 and not self._by_hand
            ):  # one end is unlike the other two
                low, middle, high = sorted(share.values())
                needed = max(high if high - middle > middle - low else middle, HEAD_SHARE)
            heads = [i for i in members if share[i] >= needed]
            tails = [i for i in members if i not in heads]
            if len(ends_at) > 1:
                roles[component] = heads, tails
            if len(members) == 2 and len(heads) == 2:
                pairs = {(heads[0], heads[1]), (heads[1], heads[0])}
            elif len(heads) == 1 or len(tails) == 1:
                pairs = {(t, h) for t in tails for h in heads}
            else:
                pairs = {(t, h) for h in heads for t in self._walk(h) if t in tails}
                lonely = [t for t in tails if all(t != a for a, _ in pairs)]
                pairs |= {(t, h) for t in lonely for h in self._walk(t) if h in heads}
                # When one start and one end are left over, they belong together.
                lonely = [t for t in tails if all(t != a for a, _ in pairs)]
                waiting = [h for h in heads if all(h != b for _, b in pairs)]
                if len(lonely) == 1 and len(waiting) == 1:
                    pairs.add((lonely[0], waiting[0]))
                if (
                    not pairs and not self._by_hand
                ):  # one line that splits up, where some heads are hard to see
                    root = min(members, key=lambda i: self.ports[i].head)
                    pairs = {(root, i) for i in members if i != root}
            for t, h in pairs:
                key = (self.ports[t].box, self.ports[h].box)
                if key[0] != key[1]:
                    found[key] = max(found.get(key, 0.0), share[h])

            head_boxes = {self.ports[i].box for i in heads}
            tail_boxes = {self.ports[i].box for i in tails}
            for a, b in straight_pairs:
                same_end = {a, b} <= head_boxes - tail_boxes or {a, b} <= tail_boxes - head_boxes
                # The straight arrow may be a line of its own, next to this connector.
                if same_end and tails and self._ports_between(a, b) <= set(members):
                    spurious.add((a, b))

        around_words = {} if self._by_hand else self._around_words(by_component)
        cut = around_words | self._interrupted(by_component, roles)
        self._cut = set(cut)
        for (tail, head), clear in cut.items():
            found.setdefault((tail, head), clear)
        return found, spurious

    def has_second_line(self, a: int, b: int) -> bool:
        """
        True if another line than the straight arrow spans the gap between two boxes.

        Text beside an arrow can touch both boxes at small distances, but is shorter than the gap.
        The second line may end on another arrow that leads to the same box.
        """
        if (a, b) in self._cut:  # a line with a gap for its words
            return True
        explained = self._ports_between(a, b)
        ends: dict[int, set[int]] = {}
        for i, port in enumerate(self.ports):
            if i not in explained and port.box in (a, b):
                ends.setdefault(port.component, set()).add(port.box)
        (ax, ay, aw, ah), (bx, by, bw, bh) = self._boxes[a], self._boxes[b]
        across = max(ax - bx - bw, bx - ax - aw)
        down = max(ay - by - bh, by - ay - ah)
        for component, boxes in ends.items():
            _, _, w, h = self._bounds[component]
            if (
                len(boxes) == 2
                and (w if across >= down else h) >= max(across, down) - 2.5 * PORT_MARGIN
            ):
                return True
        return False

    def _is_letter(self, component: int, members: list[int]) -> bool:
        """True for a small mark that boxes seem to touch, but not at its ends."""
        _, _, w, h = self._bounds[component]
        size = max(w, h)
        if len(members) < 2 or self._by_hand and len(members) > 2 or not 10 < size <= _LETTER[1]:
            return False
        for a, b in combinations((self.ports[i] for i in members), 2):
            one, two = self._boxes[a.box], self._boxes[b.box]
            shared = (
                (min(one[k] + one[k + 2], two[k] + two[k + 2]) - max(one[k], two[k]))
                / min(one[k + 2], two[k + 2])
                for k in (0, 1)
            )
            # Between two boxes that face each other the line may be as short.
            faces = a.box != b.box and max(shared) > 0.5 and len(members) == 2
            if faces or float(np.hypot(*(a.point - b.point))) > 0.75 * size:
                return False
        return True

    def _words(self, by_component: dict[int, list[int]]) -> set[int]:
        """
        Words that touch two boxes, such as the name of a circle, in a chart with clear arrowheads.

        They have more ink than a line of that length. Beside a clear arrow between the same boxes,
        whatever has no clear arrowhead is one.
        """
        if self._by_hand or self.no_heads:
            return set()
        joins: dict[int, frozenset[int]] = {}
        heads, density = {}, {}
        for component, members in by_component.items():
            boxes = frozenset(self.ports[i].box for i in members)
            if len(boxes) > 1:
                joins[component] = boxes
                heads[component] = max(self.ports[i].head for i in members)
                density[component] = self._areas[component] / sum(self._bounds[component][2:])
        clear = {c for c, head in heads.items() if head >= _SURE_HEAD}
        if len(clear) < max(2, 0.4 * len(heads)):
            return set()
        most = _DENSE * float(np.median([density[c] for c in clear]))
        found = set()
        for c, head in heads.items():
            short, long = sorted(self._bounds[c][2:])
            if not _LETTER[0] <= short <= _LETTER[1]:
                continue
            is_full = density[c] > most and head < NO_HEAD and long < 1.5 * _LETTER[1]
            beside = {o: max(self._bounds[o][2:]) for o in joins if o != c and joins[o] == joins[c]}
            # A letter can look like an arrowhead, but it is much shorter than the arrow.
            is_letter = any(
                long < min(0.4 * length, 22) or head < _TWICE and other in clear
                for other, length in beside.items()
            )
            if is_full or is_letter:
                found.add(c)
        return found

    def _around_words(self, by_component: dict[int, list[int]]) -> dict[tuple[int, int], float]:
        """Connectors cut in two by a word on them, however short what is left of them is."""
        ends = {}
        for component, members in by_component.items():
            if len({self.ports[i].box for i in members}) == 1:
                ends[component] = self.ports[max(members, key=lambda i: self.ports[i].head)]
        letters = np.zeros(self._outside.shape, np.uint8)
        for i, (x, y, w, h) in enumerate(self._bounds):
            if i and i not in by_component and _LETTER[0] <= h <= _LETTER[1] and w <= 2 * h:
                letters[y : y + h, x : x + w] = 1
        joined = cv2.morphologyEx(letters, cv2.MORPH_CLOSE, np.ones((1, _LETTER_SPACE), np.uint8))
        count, _, words, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        found: dict[tuple[int, int], float] = {}
        for x, y, w, h, _ in words[1:count]:
            if w < 0.6 * h:
                continue
            window = np.s_[
                max(y - _WORD_SPACE, 0) : y + h + _WORD_SPACE,
                max(x - _WORD_SPACE, 0) : x + w + _WORD_SPACE,
            ]
            near = [c for c in np.unique(self._labels[window]) if c in by_component]
            if len(near) != 2 or not all(c in ends for c in near):
                continue
            second, first = sorted((ends[c] for c in near), key=lambda port: -port.head)
            if first.box == second.box or self.no_heads:
                continue
            if second.head >= _CLEAR_HEAD and first.head <= _CUT_SHARE * second.head:
                found[(first.box, second.box)] = 1.0
        return found

    def _interrupted(
        self, by_component: dict[int, list[int]], roles: dict[int, tuple[list[int], list[int]]]
    ) -> dict[tuple[int, int], float]:
        """Connectors cut in two by their own label: one half leaves a box, one reaches a box."""
        halves = []
        for component, members in by_component.items():
            # The wings of an open arrowhead may count as line ends too.
            one_end = len({self.ports[i].box for i in members}) == 1
            x, y, w, h = (int(v) for v in self._bounds[component])
            port = self.ports[max(members, key=lambda i: self.ports[i].head)]
            is_small = self._areas[component] < _WING_AREA and max(w, h) < _MIN_THIN
            is_wing = is_small and (
                self._by_hand or max(w, h) < _MIN_STUB or self._has_company(port)
            )
            if not one_end or is_wing:
                continue
            mask = self._labels[y : y + h, x : x + w] == component
            end, course = _far_end(mask, port.point - [x, y])
            ends = [(end, course)]
            if port.head < 0.5:  # it may fork, as where Yes and No leave a decision together
                ends.append(_far_end(mask, end))
            for end, course in ends:
                end = end + [x, y]
                if float(np.hypot(*(end - port.point))) >= _MIN_HALF[self._by_hand]:
                    halves.append((port, end, course))

        options = []
        for i, (first, end, course) in enumerate(halves):
            for j, (second, start, back) in enumerate(halves):
                gap = start - end
                length = float(np.hypot(*gap))
                if first.box == second.box or not 1.0 < length <= _MAX_GAP:
                    continue
                # Both halves must point into the gap.
                straight = min(course @ gap, -(back @ gap)) / length
                if straight <= 0.6:
                    continue
                flow = (self._enters(first), self._enters(second))
                later = 0.0
                if self.no_heads:
                    if flow not in _STARTS:
                        continue
                elif first.head > HEAD_SHARE * second.head or second.head < _SOME_HEAD:
                    most = 0.7 if self._by_hand else second.head
                    # Both ends look alike, so only what lies on one line and runs on counts.
                    if flow != (False, True) or straight < 0.9 or first.head > most:
                        continue
                    later = _MAX_GAP
                elif second.head < 0.5:
                    later = _MAX_GAP
                options.append((later + length, i, j))
        joined: dict[tuple[int, int], float] = {}
        used: set[int] = set()
        for _, i, j in sorted(options):
            if not used & {i, j}:
                used |= {i, j}
                joined[(halves[i][0].box, halves[j][0].box)] = 1.0
        least = _LETTER[1] if self._by_hand else _MIN_THIN
        for i, (first, end, course) in enumerate(halves):
            if i not in used and float(np.hypot(*(end - first.point))) > least:
                for box in self._goes_on(first, end, course, roles):
                    joined.setdefault((first.box, box), 1.0)
        return joined

    def _has_company(self, port: Port) -> bool:
        """True if another line reaches the same side of the box."""
        return any(
            other.box == port.box
            and other.component != port.component
            and float(np.hypot(*(other.point - port.point))) < 2 * _WING_GAP
            for other in self.ports
        )

    def _goes_on(
        self, first: Port, end: np.ndarray, course: np.ndarray, roles: dict[int, tuple]
    ) -> list[int]:
        """Boxes that a line leads to which stops at a word and then ends on another arrow."""
        if self.no_heads:
            return []
        width, height = self._size
        for far in np.arange(4.0, _MAX_GAP):
            x, y = np.rint(end + far * course).astype(int)
            if not (0 <= x < width and 0 <= y < height):
                return []
            window = self._labels[max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2]
            for component in np.unique(window[window > 0]):
                if component not in roles or max(self._bounds[component][2:]) <= _MAX_TOUCH:
                    continue  # a letter
                # Only the end of a line, not one that runs across
                ys, xs = np.nonzero(
                    self._labels[max(y - 16, 0) : y + 17, max(x - 16, 0) : x + 17] == component
                )
                points = np.stack([xs + max(x - 16, 0), ys + max(y - 16, 0)], axis=1) - [x, y]
                along, across = points @ course, points @ np.array([-course[1], course[0]])
                is_end = along.min() > -3.5 and along.max() > 10 and np.abs(across).max() < 5
                # Or it ends there, at the side of the other one, and does not cross it.
                is_end |= (
                    not self._by_hand
                    and along.max() < 14
                    and np.ptp(across) > 20
                    and self._stops(x, y, course)
                )
                heads = [self.ports[i] for i in roles[component][0]]
                if is_end and max(h.head for h in heads) > 2 * first.head:
                    return [h.box for h in heads if h.box != first.box]
                return []
        return []

    def _stops(self, x: int, y: int, course: np.ndarray) -> bool:
        """True if nothing goes on behind a line that a course runs into."""
        ahead = np.rint([x, y] + np.arange(15.0, 32.0)[:, None] * course).astype(int)
        ahead = ahead[(ahead >= 0).all(axis=1) & (ahead < self._size).all(axis=1)]
        return not self._wide[ahead[:, 1], ahead[:, 0]].any()

    # -- following a line through crossings -------------------------------------------------

    def _run(self, start: np.ndarray, direction: np.ndarray, length: float) -> float:
        """Inked length along a ray, up to `length`."""
        width, height = self._size
        for d in np.arange(1.0, length + 0.5):
            x, y = np.rint(start + d * direction).astype(int)
            if not (0 <= x < width and 0 <= y < height) or not self._wide[y, x]:
                return d - 1.0
        return length

    def _recentre(self, point: np.ndarray, direction: np.ndarray) -> np.ndarray:
        normal = np.array([-direction[1], direction[0]])
        left, right = self._run(point, normal, 7.0), self._run(point, -normal, 7.0)
        if max(left, right) > 5.0:  # a crossing or junction, not the line's own width
            return point
        return point + normal * (left - right) / 2.0

    def _port_at(self, point: np.ndarray, start: int) -> int | None:
        distances = [
            (float(np.hypot(*(p.point - point))), i) for i, p in enumerate(self.ports) if i != start
        ]
        if not distances:
            return None
        distance, index = min(distances)
        return index if distance <= 6.0 else None

    def _walk(self, start: int) -> set[int]:
        """Ports reached from a port, going straight on wherever lines cross."""
        port = self.ports[start]
        heading = _outward(self._boxes[port.box], port.point)
        reached: set[int] = set()
        seen: set[tuple[int, int, int]] = set()
        stack = [(port.point + 2.0 * heading, heading, 0, 0.0)]
        steps = 0

        while stack:
            point, heading, turns, since_turn = stack.pop()
            trail = [point]
            while steps < _MAX_STEPS and self._steps < _MAX_ALL_STEPS:
                steps += 1
                self._steps += 1
                hit = self._port_at(point, start)
                if hit is not None:
                    reached.add(hit)
                    break

                angle = round(math.atan2(heading[1], heading[0]) / (math.pi / 8))
                key = (int(point[0] // 2), int(point[1] // 2), angle)  # finer than one step
                if key in seen:
                    break
                seen.add(key)

                ahead = [(self._run(point, _rotate(heading, a), _LOOK), a) for a in _GENTLE]
                longest = max(length for length, _ in ahead)

                if turns < _MAX_TURNS and since_turn > 8.0:
                    left, right = (self._side(point, heading, side) for side in (1.0, -1.0))
                    # A line on one side is a T junction: follow it too. On both sides it is a
                    # crossing: carry straight on.
                    side = 1.0 if right is None else -1.0
                    branch = left if right is None else right
                    alone = (left is None) != (right is None) and self._blank(point, heading, -side)
                    if branch is not None and alone and longest >= _LOOK:
                        origin, turn = branch
                        stack.append((origin + 4.0 * turn, turn, turns + 1, 0.0))

                if longest < _LOOK:
                    near = self._near_port(point, start)
                    if near is not None:
                        reached.add(near)
                    elif turns < _MAX_TURNS:
                        for origin, turn in self._corner_turns(point, heading):
                            stack.append((origin + 4.0 * turn, turn, turns + 1, 0.0))
                    break

                best = next(a for length, a in ahead if length >= _LOOK)
                heading = _rotate(heading, best * 0.6)
                point = self._recentre(point + _STEP * heading, heading)
                trail.append(point)
                if len(trail) > 5:  # follow the line itself, not the last correction
                    moved = point - trail[-6]
                    heading = moved / max(float(np.hypot(*moved)), 1e-9)
                since_turn += _STEP
        return reached

    def _side(
        self, point: np.ndarray, heading: np.ndarray, side: float
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Where a line leaves sideways within a few pixels of a point, if one does."""
        turn = _rotate(heading, side * math.pi / 2)
        shifts = [
            shift
            for shift in range(-4, 5)
            if self._run(point + shift * heading, turn, _TURN_LOOK) >= _TURN_LOOK
        ]
        if not shifts:
            return None
        return point + shifts[len(shifts) // 2] * heading, turn

    def _blank(self, point: np.ndarray, heading: np.ndarray, side: float) -> bool:
        """No line at all on one side, checked wider than _side so crossings are not missed."""
        turn = _rotate(heading, side * math.pi / 2)
        return all(self._run(point + s * heading, turn, _LOOK) < _LOOK for s in range(-8, 9))

    def _near_port(self, point: np.ndarray, start: int) -> int | None:
        for i, p in enumerate(self.ports):
            if i != start and float(np.hypot(*(p.point - point))) <= _LOOK + 5.0:
                return i
        return None

    def _corner_turns(
        self, point: np.ndarray, heading: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """New (start, direction) pairs where a line ends in a corner or the stem of a T."""
        turns = []
        for side in (1.0, -1.0):
            options = []
            for shift in range(-6, 9):  # the corner may lie just behind or just ahead
                origin = point + shift * heading
                if self._run(origin - heading, heading, 1.0) < 1.0:
                    continue
                for angle in _SHARP:
                    if angle * side > 0:
                        turn = _rotate(heading, angle)
                        if self._run(origin, turn, _TURN_LOOK) >= _TURN_LOOK:
                            options.append((abs(abs(angle) - math.pi / 2), shift, turn))
            if options:
                squarest = min(o[0] for o in options)
                best = [o for o in options if o[0] == squarest]
                _, shift, turn = best[len(best) // 2]  # middle of the line's own width
                turns.append((point + shift * heading, turn))
        return turns
