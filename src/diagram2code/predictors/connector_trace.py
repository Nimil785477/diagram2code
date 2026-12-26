"""Trace connectors that bend, so elbow and curved arrows count as edge evidence.

A straight-line check misses any connector that turns. Here the boxes are masked out, and the
ink that remains is followed from box to box. The place where a connector meets a box is a
"port". Ports already explained by a straight arrow are left alone.

Uses node boxes and pixels only, never reference edges.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

Box = tuple[float, float, float, float]
HeadMatcher = Callable[[np.ndarray, np.ndarray, np.ndarray], float]

PORT_MARGIN = 5  # px between a box border and the ring where ports are read
HEAD_MIN = 0.6  # arrowhead match needed to call a port the target end
HEAD_SLACK = 0.25  # how much weaker than the clearest arrowhead another one may be

_WING_GAP = 10.0  # px between the line and the wings of an open arrowhead
_WING_AREA = 40  # px of ink in one wing, at most
_MIN_CONNECTOR = 14  # px, shortest line that can join two boxes without touching them
_MIN_REACH, _MAX_REACH = 14.0, 26.0  # px a connector may stop short of a box
_STEP = 3.0
_LOOK = 7.0  # ink needed ahead to keep going
_TURN_LOOK = 12.0  # ink needed to count as a new direction at a corner or junction
_MAX_TURNS = 5
_MAX_STEPS = 1500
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
    def __init__(self, ink: np.ndarray, boxes: list[Box], match_head: HeadMatcher) -> None:
        self._boxes = boxes
        self._ink = ink
        height, width = ink.shape
        outside = ink.astype(np.uint8)
        for x, y, w, h in boxes:
            x0, y0 = max(0, round(x) - PORT_MARGIN + 1), max(0, round(y) - PORT_MARGIN + 1)
            x1, y1 = round(x + w) + PORT_MARGIN, round(y + h) + PORT_MARGIN
            outside[y0 : max(y1, 0), x0 : max(x1, 0)] = 0
        self._outside = outside
        # Tolerate one-pixel centring errors while following a line.
        self._wide = cv2.dilate(outside, np.ones((3, 3), np.uint8)) > 0
        self._size = (width, height)
        _, self._labels, stats, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
        self._areas = stats[:, cv2.CC_STAT_AREA]
        self._bounds = stats[:, :4]
        self.ports = self._find_ports(match_head)
        self.ports += self._find_loose_ends(match_head)

    def _find_ports(self, match_head: HeadMatcher) -> list[Port]:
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
                point = np.array([xs.mean() + cx0, ys.mean() + cy0])
                touches.append((point, int(self._labels[ys[0] + cy0, xs[0] + cx0])))
            for point, component in self._drop_wings(touches):
                head = self._port_head(index, point, component, match_head)
                ports.append(Port(index, point, component, head))
        return ports

    def _find_loose_ends(self, match_head: HeadMatcher) -> list[Port]:
        """Ports for connectors that stop just short of a box."""
        taken = {(port.box, port.component) for port in self.ports}
        attached = {component for _, component in taken}
        found: list[Port] = []
        for component in range(1, len(self._areas)):
            x, y, w, h = (int(v) for v in self._bounds[component])
            if self._areas[component] < _WING_AREA or max(w, h) < _MIN_CONNECTOR:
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
                    port = self._loose_end(index, component, pixels, reach, match_head)
                    if port is not None:
                        found.append(port)
        return found

    def _loose_end(
        self,
        index: int,
        component: int,
        pixels: np.ndarray,
        reach: float,
        match_head: HeadMatcher,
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
        tips = point + np.arange(-6.0, 5.0)[:, None] * heading
        return Port(index, point, component, match_head(self._ink, tips, heading))

    def _drop_wings(self, touches: list[tuple[np.ndarray, int]]) -> list[tuple[np.ndarray, int]]:
        """Ignore short strokes beside a line: the wings of an open arrowhead."""

        def is_wing(point: np.ndarray, component: int) -> bool:
            return self._areas[component] <= _WING_AREA and any(
                self._areas[other] > _WING_AREA
                and float(np.hypot(*(point - neighbour))) <= _WING_GAP
                for neighbour, other in touches
            )

        return [touch for touch in touches if not is_wing(*touch)]

    def _port_head(
        self, index: int, point: np.ndarray, component: int, match_head: HeadMatcher
    ) -> float:
        box = self._boxes[index]
        directions = [-_outward(box, point)]

        # Curved connectors rarely arrive exactly perpendicular: also try the local direction.
        px, py = round(point[0]), round(point[1])
        x0, y0 = max(px - 16, 0), max(py - 16, 0)
        ys, xs = np.nonzero(self._labels[y0 : py + 17, x0 : px + 17] == component)
        offset = np.stack([xs + x0 - point[0], ys + y0 - point[1]], axis=1)
        ring = offset[np.hypot(offset[:, 0], offset[:, 1]) > 9.0]
        if len(ring):
            local = -ring.mean(axis=0)
            norm = float(np.hypot(*local))
            if norm > 4.0:
                directions.append(local / norm)

        depth = min(box[2], box[3]) / 2.0 + PORT_MARGIN
        best = 0.0
        for direction in directions:
            tips = point + np.arange(-2.0, depth)[:, None] * direction
            best = max(best, match_head(self._ink, tips, direction))
        return best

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
    ) -> tuple[dict[tuple[int, int], Port], set[tuple[int, int]]]:
        """
        Return (links, spurious).

        links: directed (source box, target box) -> target port.
        spurious: straight pairs that are really the shared trunk of a bent connector, such as
        the line between two targets of one fan-out.
        """
        explained = self.explained_ports(straight_pairs)
        by_component: dict[int, list[int]] = {}
        for i, port in enumerate(self.ports):
            by_component.setdefault(port.component, []).append(i)

        found: dict[tuple[int, int], Port] = {}
        spurious: set[tuple[int, int]] = set()

        def add(tail: Port, head: Port) -> None:
            key = (tail.box, head.box)
            if tail.box != head.box and (key not in found or head.head > found[key].head):
                found[key] = head

        for members in by_component.values():
            if explained.issuperset(members):
                continue
            # Where a line leaves a box can look a little like an arrowhead: compare with the
            # clearest one on the same connector.
            clearest = max(self.ports[i].head for i in members)
            needed = max(HEAD_MIN, clearest - HEAD_SLACK)
            heads = [i for i in members if self.ports[i].head >= needed]
            tails = [i for i in members if i not in heads]
            if not heads:
                continue
            if len(members) == 2 and len(heads) == 2:
                first, second = self.ports[heads[0]], self.ports[heads[1]]
                add(first, second)
                add(second, first)
            elif len(heads) == 1 or len(tails) == 1:
                for t in tails:
                    for h in heads:
                        add(self.ports[t], self.ports[h])
            else:
                for h in heads:
                    for t in self._walk(h):
                        if t in tails:
                            add(self.ports[t], self.ports[h])

            head_boxes = {self.ports[i].box for i in heads}
            tail_boxes = {self.ports[i].box for i in tails}
            for a, b in straight_pairs:
                same_end = {a, b} <= head_boxes - tail_boxes or {a, b} <= tail_boxes - head_boxes
                if same_end and tails:
                    spurious.add((a, b))
        return found, spurious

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
            while steps < _MAX_STEPS:
                steps += 1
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
