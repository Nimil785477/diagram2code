# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Trace connectors that bend, so elbow and curved arrows count as edge evidence.

A straight-line check misses any connector that turns. Here the boxes are masked out, and the
ink that remains is followed from box to box. The place where a connector meets a box is a
"port". Ports already explained by a straight arrow are left alone.

Uses node boxes and pixels only, never reference edges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .arrowhead import depth_inside, head_score

Box = tuple[float, float, float, float]

PORT_MARGIN = 5  # px between a box border and the ring where ports are read
HEAD_SHARE = 0.4  # how clear an arrowhead must be, next to the clearest on the same connector
BOTH_ENDS = 0.85  # the same for a line with two ends, where one arrowhead is the rule
FAINT_HEAD = 0.005  # below this no end of a connector looks like an arrowhead

_PEN_LIFT = 7  # px between a line and its arrowhead, or two parts of a line, drawn by hand
_WING_GAP = 10.0  # px between the line and the wings of an open arrowhead
_WING_AREA = 40  # px of ink in one wing, at most
_MIN_INK = 24  # px of ink in such a line, at least
_MIN_CONNECTOR = 14  # px, shortest line that can join two boxes without touching them
_MIN_REACH, _MAX_REACH = 14.0, 26.0  # px a connector may stop short of a box
_MIN_HALF = 9.0  # px, shortest visible part of a connector that its label interrupts
_MAX_GAP = 60.0  # px a label may hide
_MAX_TOUCH = 20  # px of a box side one line end can take up
_STEP = 3.0
_LOOK = 7.0  # ink needed ahead to keep going
_TURN_LOOK = 12.0  # ink needed to count as a new direction at a corner or junction
_MAX_TURNS = 5
_MAX_STEPS = 1500
_MAX_ALL_STEPS = 8000  # for a whole picture. Only cluttered photos come near this
_GENTLE = tuple(math.radians(a) for a in (0, 8, -8, 16, -16, 26, -26, 38, -38))
_SHARP = tuple(math.radians(a) for a in (60, -60, 75, -75, 90, -90, 105, -105, 120, -120))


@dataclass(frozen=True)
class Port:
    box: int
    point: np.ndarray
    component: int
    head: float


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


class ConnectorTracer:
    def __init__(
        self, ink: np.ndarray, boxes: list[Box], *, read_heads: bool = True, by_hand: bool = False
    ) -> None:
        self._read_heads = read_heads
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
        return head_score(self._ink, point, heading, 0, depth, by_hand=self._by_hand)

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

    def _ports_between(self, a: int, b: int) -> set[int]:
        between: set[int] = set()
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

        for members in by_component.values():
            if explained.issuperset(members):
                continue
            # A connector has an arrowhead somewhere. If none is clear, the clearest end counts.
            clearest = max(self.ports[i].head for i in members)
            if clearest < FAINT_HEAD:
                continue
            share = {i: self.ports[i].head / clearest for i in members}
            needed = BOTH_ENDS if len(members) == 2 else HEAD_SHARE
            heads = [i for i in members if share[i] >= needed]
            tails = [i for i in members if i not in heads]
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

        for (tail, head), clear in self._interrupted(by_component).items():
            found.setdefault((tail, head), clear)
        return found, spurious

    def has_second_line(self, a: int, b: int, straight_pairs: list[tuple[int, int]]) -> bool:
        """
        True if another line than the straight arrow spans the gap between two boxes.

        Text beside an arrow can touch both boxes at small distances, but is shorter than the gap.
        """
        explained = self.explained_ports(straight_pairs)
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

    def _interrupted(self, by_component: dict[int, list[int]]) -> dict[tuple[int, int], float]:
        """Connectors cut in two by their own label: one half leaves a box, one reaches a box."""
        halves = []
        for component, members in by_component.items():
            if len(members) != 1 or self._areas[component] < _WING_AREA:
                continue
            port = self.ports[members[0]]
            x, y, w, h = (int(v) for v in self._bounds[component])
            ys, xs = np.nonzero(self._labels[y : y + h, x : x + w] == component)
            pixels = np.stack([xs + x, ys + y], axis=1).astype(float)
            away = np.hypot(*(pixels - port.point).T)
            end = pixels[away >= away.max() - 1.5].mean(axis=0)
            near = pixels[(np.hypot(*(pixels - end).T) > 5) & (np.hypot(*(pixels - end).T) < 16)]
            if away.max() < _MIN_HALF or not len(near):
                continue
            course = end - near.mean(axis=0)
            halves.append((port, end, course / max(float(np.hypot(*course)), 1e-9)))

        options = []
        for i, (first, end, course) in enumerate(halves):
            for j, (second, start, back) in enumerate(halves):
                gap = start - end
                length = float(np.hypot(*gap))
                if first.box == second.box or not 1.0 < length <= _MAX_GAP:
                    continue
                if second.head < 0.5 or first.head > HEAD_SHARE * second.head:
                    continue
                # Both halves must point into the gap.
                if min(course @ gap, -(back @ gap)) > 0.6 * length:
                    options.append((length, i, j))
        joined: dict[tuple[int, int], float] = {}
        used: set[int] = set()
        for _, i, j in sorted(options):
            if not used & {i, j}:
                used |= {i, j}
                joined[(halves[i][0].box, halves[j][0].box)] = 1.0
        return joined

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
