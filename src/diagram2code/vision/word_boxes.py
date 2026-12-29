# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"""Tell the small boxes around words on an arrow from steps.

Mermaid and other programs put the words of an arrow on a patch of another colour, in newer
versions with an outline. It looks like a step that the arrow passes through, but the
arrow has no head there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Box = tuple[float, float, float, float]
Edge = tuple[int, int]

_SAME_FILL = 12  # levels by which two boxes of one fill colour differ, at most
_USUAL = 0.34  # part of the real steps that have a fill, from which it is one that steps have
_WITH_HEADS = 0.3  # part of the lines with an arrowhead in a chart that has them, at least
_BOTH = 0.85  # the same for a second head, at the other end of the arrow
_NEXT = 0.8  # the same next to a clear one at the other end of that piece of line
_HALF = 0.5  # and how clear the second head of one arrow is, next to the first
_TINY = 0.62  # width and height of such a box next to the usual ones, at most
_LOW = 0.75  # height of the words on an arrow with two heads, next to a step, at most
_HEAD = 0.35  # how clear an arrowhead is, at least, next to the clearest one


@dataclass(frozen=True)
class Words:
    """A box with the words of an arrow, the arrows that go on through it, and its two pieces."""

    box: int
    before: int
    after: int
    is_double: bool = False  # heads at both ends


def find_word_boxes(
    boxes: dict[int, Box],
    fills: dict[int, np.ndarray],
    joined: dict[Edge, tuple[float, float]],
    edges: list[Edge],
    marks: set[int],
) -> list[Words]:
    """
    Boxes that hold the words of an arrow.

    `joined` tells for each pair (a, b) that a line joins how clear the arrowhead is at a and at b.
    `marks` are symbols without words, which are never one.
    """
    around: dict[int, dict[int, tuple[float, float]]] = {i: {} for i in boxes}
    for (a, b), (at_a, at_b) in joined.items():
        around[a][b] = (at_a, at_b)
        around[b][a] = (at_b, at_a)
    heads = [max(ends) for ends in joined.values()]
    if not heads or np.mean([head >= _HEAD for head in heads]) < _WITH_HEADS:
        return []  # a chart without arrowheads says nothing about this
    neighbours: dict[int, set[int]] = {i: set() for i in boxes}
    for a, b in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)

    height = float(np.median([box[3] for box in boxes.values()]))

    def passes(i: int) -> bool:
        # Right before a step, the head of the arrow at that step nearly touches the words.
        ends = around[i].values()
        if len(ends) != 2 or not neighbours[i] <= set(around[i]):
            return False  # another line, which has more than two ends, arrives here too
        second, first = sorted(there for _, there in ends)
        if second >= max(_HEAD, _HALF * first) and boxes[i][3] > _LOW * height:
            return False  # a first step, with an arrow to each of two others
        return all(here < max(_HEAD, _NEXT * there) for here, there in ends)

    maybe = {i for i in boxes if i not in marks and passes(i)}
    steps = [i for i in boxes if i not in maybe and i not in marks]
    if not maybe or not steps:
        return _tiny_ones(boxes, fills, around, marks, set())

    def share(i: int) -> float:
        """How many of the real steps look like this box."""
        same = [np.abs(fills[k] - fills[i]).max() <= _SAME_FILL for k in steps]
        return sum(same) / len(same)

    # Others in the colour of certain ones are the same, although a curve may look like a head.
    sure = [fills[i] for i in maybe if share(i) < _USUAL]
    maybe |= {
        i
        for i in steps
        if len(around[i]) == 2 and any(np.abs(fills[i] - f).max() <= _SAME_FILL for f in sure)
    }

    def has_twin(i: int) -> bool:
        """True if a certain step has the same colour and height, and is no larger."""
        return any(
            np.abs(fills[k] - fills[i]).max() <= _SAME_FILL
            and abs(boxes[k][3] - boxes[i][3]) <= 0.12 * boxes[i][3]
            and len(around[k]) != 2
            for k in steps
        )

    found = []
    for i in sorted(maybe):
        if has_twin(i):
            continue
        (a, (_, at_a)), (b, (_, at_b)) = around[i].items()
        if share(i) >= _USUAL or a in maybe and b in maybe and share(a) < _USUAL > share(b):
            continue
        if max(at_a, at_b) < _HEAD:  # no head at all: as the arrows were read
            is_forward = (a, i) in edges or (i, b) in edges
            found.append(Words(i, a, b) if is_forward else Words(i, b, a))
        elif at_b >= at_a:
            found.append(Words(i, a, b, at_a >= _BOTH))
        else:
            found.append(Words(i, b, a, at_b >= _BOTH))
    return found + _tiny_ones(boxes, fills, around, marks, {word.box for word in found})


def _tiny_ones(
    boxes: dict[int, Box],
    fills: dict[int, np.ndarray],
    around: dict[int, dict[int, tuple[float, float]]],
    marks: set[int],
    known: set[int],
) -> list[Words]:
    """
    Boxes far smaller than the steps, of a fill that steps do not have.

    Two or more of them in a chart are words, whatever the ends of their lines look like. If one
    lies right at a step, the line between them is too short to be found.
    """
    wide, high = (float(np.median([box[k] for box in boxes.values()])) for k in (2, 3))
    tiny = {i for i, b in boxes.items() if b[2] < _TINY * wide and b[3] < _TINY * high} - marks
    steps = [i for i in boxes if i not in tiny and i not in marks and i not in known]
    if len(tiny) < 2 or len(steps) < 2:
        return []

    def alike(i: int, others: list[int]) -> float:
        return float(np.mean([np.abs(fills[k] - fills[i]).max() <= _SAME_FILL for k in others]))

    found = []
    for i in sorted(tiny - known):
        if alike(i, steps) >= _USUAL or alike(i, sorted(tiny)) < 0.5:
            continue
        ends = [k for k in around[i] if k in steps]
        if len(ends) == 1:
            near = sorted((_gap(boxes[i], boxes[k]), k) for k in steps if k != ends[0])
            if near[0][0] > 0.5 * high:
                continue
            here, there = around[i][ends[0]]
            # Without a clear head: words lie close to the step that the arrow leaves.
            leads_on = there >= here or max(here, there) < _HEAD
            pair = (near[0][1], ends[0]) if leads_on else (ends[0], near[0][1])
        elif len(ends) == 2:
            pair = tuple(sorted(ends, key=lambda k: around[i][k][1]))
        else:
            continue
        found.append(Words(i, *pair))
    return found


def _gap(a: Box, b: Box) -> float:
    across = max(a[0] - b[0] - b[2], b[0] - a[0] - a[2], 0.0)
    return float(np.hypot(across, max(a[1] - b[1] - b[3], b[1] - a[1] - a[3], 0.0)))
