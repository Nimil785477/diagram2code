# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Image evidence for candidate edges.

Geometry alone cannot tell a left-to-right diagram from a right-to-left one. These features
read the diagram image instead: is there a line between two boxes, and at which end is the
arrowhead? They use node boxes and pixels only, never reference edges.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from diagram2code.vision.dashes import join_dashed_connectors
from diagram2code.vision.preprocess import fine_ink, is_paper, page_lines, read_image, to_gray

from .arrowhead import depth_inside, fill_hollow_heads, head_score, sample
from .connector_trace import BOTH_ENDS, FAINT_HEAD, ConnectorTracer

IMAGE_FEATURE_NAMES = [
    "line_ink",
    "head_at_target",
    "head_at_source",
]

_BOX_MARGIN = 5.0  # px around a box border that belongs to the box, not to the line
_LINE_HALF_WIDTH = 2  # px tolerance either side of the straight centre line
_NODE_SIDE = 62.0  # px, short side of a typical node once an image is at reading size
_LINE_WIDTH = 2.6  # px, and the width of its lines
_MAX_ENLARGE = 3.0
_RULED = 0.98  # inked part of a row of pixels along the side of a box drawn by a program


def image_feature_names() -> list[str]:
    return IMAGE_FEATURE_NAMES.copy()


def load_gray(image_path: str | Path | None) -> np.ndarray | None:
    """Grayscale image with dark strokes on a light background, or None if it cannot be read."""
    if image_path is None or not Path(image_path).is_file():
        return None
    image = read_image(image_path)
    return None if image is None else to_gray(image)


def load_ink_mask(image_path: str | Path | None) -> np.ndarray | None:
    """Return a boolean mask of drawn pixels, or None if the image cannot be decoded."""
    gray = load_gray(image_path)
    return None if gray is None else fine_ink(gray)


def _clear_marks(ink: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> None:
    """Hollow out bars and dots, in place. A line that starts at one would seem to end in a head."""
    for x, y, w, h in boxes:
        long, short = max(w, h), max(min(w, h), 1.0)
        if short > 0.5 * _NODE_SIDE or not (long > 2.6 * short or long < 1.4 * short):
            continue
        rows = slice(max(int(y) + 3, 0), int(y + h) - 3)
        columns = slice(max(int(x) + 3, 0), int(x + w) - 3)
        if ink[rows, columns].size and ink[rows, columns].mean() > (
            0.3 if long > short * 2 else 0.6
        ):
            ink[rows, columns] = False


def _box(node: dict[str, Any]) -> tuple[float, float, float, float]:
    x, y, w, h = node["bbox"]
    return float(x), float(y), float(w), float(h)


def _center(node: dict[str, Any]) -> np.ndarray:
    x, y, w, h = _box(node)
    return np.array([x + w / 2.0, y + h / 2.0])


def _inside(points: np.ndarray, node: dict[str, Any], margin: float) -> np.ndarray:
    x, y, w, h = _box(node)
    return (
        (points[:, 0] >= x - margin)
        & (points[:, 0] <= x + w + margin)
        & (points[:, 1] >= y - margin)
        & (points[:, 1] <= y + h + margin)
    )


def _line_ink(
    ink: np.ndarray,
    source: dict[str, Any],
    target: dict[str, Any],
    nodes: list[dict[str, Any]],
) -> float:
    """Inked fraction of the gap between two boxes; 0 if a third box is in the way."""
    start, end = _center(source), _center(target)
    length = float(np.hypot(*(end - start)))
    if length < 1.0:
        return 0.0

    direction = (end - start) / length
    points = start + np.arange(0.0, length + 1.0)[:, None] * direction
    gap = points[~(_inside(points, source, _BOX_MARGIN) | _inside(points, target, _BOX_MARGIN))]
    if len(gap) == 0:
        return 0.0

    normal = np.array([-direction[1], direction[0]])
    offsets = np.arange(-_LINE_HALF_WIDTH, _LINE_HALF_WIDTH + 1)[None, :, None] * normal
    if len(gap) > 40:  # most pairs have nothing between them: look at a few points first
        few = gap[:: len(gap) // 20]
        if sample(ink, few[:, None, :] + offsets).any(axis=1).mean() < 0.5:
            return 0.0
    inked = float(sample(ink, gap[:, None, :] + offsets).any(axis=1).mean())
    if inked == 0.0:
        return 0.0

    pair_ids = {str(source["id"]), str(target["id"])}
    for node in nodes:
        if str(node["id"]) not in pair_ids and _inside(points, node, -_BOX_MARGIN).any():
            return 0.0
    return inked


def _straight_head(
    ink: np.ndarray, source: dict[str, Any], target: dict[str, Any], by_hand: bool
) -> float:
    """How strongly a straight line between two box centres ends in an arrowhead at `target`."""
    start, end = _center(source), _center(target)
    length = float(np.hypot(*(end - start)))
    if length < 1.0:
        return 0.0
    direction = (end - start) / length
    points = start + np.arange(0.0, length + 1.0)[:, None] * direction
    inside = points[_inside(points, target, _BOX_MARGIN)]
    if len(inside) == 0:
        return 0.0
    depth = depth_inside(_box(target), inside[0])
    return head_score(ink, inside[0], -direction, 0, depth, by_hand=by_hand)


def extract_image_features(
    ink: np.ndarray,
    source_node: dict[str, Any],
    target_node: dict[str, Any],
    candidate_nodes: list[dict[str, Any]],
    *,
    by_hand: bool = False,
) -> list[float]:
    """Image features for an ordered pair, in IMAGE_FEATURE_NAMES order."""
    return [
        _line_ink(ink, source_node, target_node, candidate_nodes),
        _straight_head(ink, source_node, target_node, by_hand),
        _straight_head(ink, target_node, source_node, by_hand),
    ]


_STRAIGHT_INK = 0.9  # line ink needed before a pair counts as joined by a straight arrow


def image_features_by_pair(
    ink: np.ndarray, nodes: list[dict[str, Any]], *, by_hand: bool = False, paper: bool = False
) -> dict[tuple[str, str], list[float]]:
    """Image features for every ordered pair, in IMAGE_FEATURE_NAMES order.

    Straight arrows are read directly. Ink that no straight arrow explains is then traced, so
    a pair joined by a bent connector gets the values an equivalent straight arrow would get.
    Pairs with nothing drawn between them are all zeros.
    """
    ids = [str(node["id"]) for node in nodes]
    if len(set(ids)) != len(ids):
        raise ValueError("node ids must be unique")
    count = len(nodes)
    features = {(a, b): [0.0, 0.0, 0.0] for a in ids for b in ids if a != b}

    boxes = [_box(node) for node in nodes]
    ink = ink.copy()
    ink &= ~page_lines(ink, boxes)
    join_dashed_connectors(ink, boxes)
    _clear_marks(ink, boxes)
    fill_hollow_heads(ink, boxes)
    straight = [
        (a, b)
        for a, b in combinations(range(count), 2)
        if _line_ink(ink, nodes[a], nodes[b], nodes) >= _STRAIGHT_INK
    ]
    tracer = ConnectorTracer(ink, boxes, by_hand=by_hand)
    # On photos faint heads are the rule, so there the clearest end counts instead.
    no_heads = not paper and tracer.read_flow()
    links, spurious = tracer.links(straight)
    joined = set(straight) - spurious
    for a, b in joined:
        line, at_b, at_a = extract_image_features(ink, nodes[a], nodes[b], nodes, by_hand=by_hand)
        # Also read where the line really meets the boxes, and trust the clearer reading.
        read_b, read_a = (tracer.flow_between if no_heads else tracer.heads_between)(a, b)
        if no_heads or abs(read_b - read_a) > abs(at_b - at_a):
            at_b, at_a = read_b, read_a
        clearest = max(at_a, at_b)
        if clearest >= FAINT_HEAD:
            at_a, at_b = (v / clearest if v >= BOTH_ENDS * clearest else 0.0 for v in (at_a, at_b))
        features[(ids[a], ids[b])] = [line, at_b, at_a]
        features[(ids[b], ids[a])] = [line, at_a, at_b]

    for (a, b), head in links.items():
        if (min(a, b), max(a, b)) in joined:
            # A line of its own may lead back, as in a loop between two steps.
            is_new = head >= BOTH_ENDS and features[(ids[a], ids[b])][1] == 0.0
            if is_new and tracer.has_second_line(a, b, straight):
                features[(ids[a], ids[b])] = [1.0, head, 0.0]
            continue
        back = links.get((b, a), 0.0)
        features[(ids[a], ids[b])] = [1.0, head, back]
        if (b, a) not in links:
            features[(ids[b], ids[a])] = [1.0, 0.0, head]
    return features


def read_connectors(
    gray: np.ndarray, nodes: list[dict[str, Any]]
) -> dict[tuple[str, str], list[float]]:
    """Image features for every ordered pair, read at a size where strokes look as expected."""
    if not nodes:
        return {}
    paper = is_paper(gray)
    scale = reading_scale(gray, nodes)
    if scale != 1.0:
        smooth = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=smooth)
        nodes = [{**node, "bbox": [v * scale for v in node["bbox"]]} for node in nodes]
    ink = fine_ink(gray)
    by_hand = paper or drawn_by_hand(ink, nodes)
    return image_features_by_pair(ink, nodes, by_hand=by_hand, paper=paper)


def drawn_by_hand(ink: np.ndarray, nodes: list[dict[str, Any]]) -> bool:
    """True if no node is a rectangle with four perfectly straight sides."""
    return not any(_is_ruled(ink, _box(node)) for node in nodes)


def _is_ruled(ink: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    x, y, w, h = box
    for lines, along, across in ((ink, (x, w), (y, h)), (ink.T, (y, h), (x, w))):
        first, last = int(along[0] + 0.2 * along[1]), int(along[0] + 0.8 * along[1])
        for side in (across[0], across[0] + across[1]):
            strip = lines[max(int(side) - 5, 0) : int(side) + 6, max(first, 0) : last]
            if strip.size == 0 or strip.mean(axis=1).max() < _RULED:
                return False
    return True


def reading_scale(gray: np.ndarray, nodes: list[dict[str, Any]]) -> float:
    """Zoom that gives nodes, lines and arrowheads about the size the model was fitted to."""
    side = float(np.median([min(_box(node)[2:]) for node in nodes]))
    scale = min(_NODE_SIDE / max(side, 1.0), _MAX_ENLARGE)
    thickness = _line_thickness(gray, nodes) * scale
    if thickness > 1.6 * _LINE_WIDTH:  # a thick line would look like one long arrowhead
        scale *= _LINE_WIDTH / thickness
    return scale if abs(scale - 1.0) > 0.03 else 1.0


def _line_thickness(gray: np.ndarray, nodes: list[dict[str, Any]]) -> float:
    lines = fine_ink(gray).astype(np.uint8)
    for x, y, w, h in ((int(v) for v in _box(node)) for node in nodes):
        # A detected box can be a little too small: leave no thin rest of its outline.
        lines[max(y - 9, 0) : y + h + 10, max(x - 9, 0) : x + w + 10] = 0
    depth = cv2.distanceTransform(lines, cv2.DIST_L2, 3)
    ridge = depth[(depth > 0) & (depth >= cv2.dilate(depth, np.ones((3, 3), np.uint8)))]
    return 2.0 * float(np.median(ridge)) - 1.0 if ridge.size else 0.0
