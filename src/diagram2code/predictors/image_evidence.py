"""Image evidence for candidate edges.

Geometry alone cannot tell a left-to-right diagram from a right-to-left one. These features
read the diagram image instead: is there a line between two boxes, and at which end is the
arrowhead? They use node boxes and pixels only, never reference edges.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .connector_trace import ConnectorTracer

IMAGE_FEATURE_NAMES = [
    "line_ink",
    "head_at_target",
    "head_at_source",
]

_BOX_MARGIN = 5.0  # px around a box border that belongs to the box, not to the line
_LINE_HALF_WIDTH = 2  # px tolerance either side of the straight centre line
_HEAD_DEPTHS = (7.0, 9.0, 12.0, 16.0)  # arrowhead lengths to look for, in px
_PORT_HEAD_DEPTHS = (7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 16.0)
_HEAD_SLOPE = math.tan(math.pi / 6)
_HEAD_FLANK_GAP = 3.0


def image_feature_names() -> list[str]:
    return IMAGE_FEATURE_NAMES.copy()


def load_ink_mask(image_path: str | Path | None) -> np.ndarray | None:
    """Return a boolean mask of drawn pixels, or None if the image cannot be decoded."""
    if image_path is None:
        return None
    path = Path(image_path)
    if not path.is_file():
        return None

    # imdecode instead of imread: imread fails on non-ASCII paths on Windows.
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if raw.size == 0:
        return None
    gray = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = binary > 0
    # Light strokes on a dark background: the strokes are the minority class.
    return ~ink if ink.mean() > 0.5 else ink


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


def _sample(ink: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Read the mask at (..., 2) xy points. Points outside the image count as blank."""
    height, width = ink.shape
    xs = np.rint(points[..., 0]).astype(int)
    ys = np.rint(points[..., 1]).astype(int)
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    out = np.zeros(xs.shape, dtype=bool)
    out[valid] = ink[ys[valid], xs[valid]]
    return out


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

    pair_ids = {str(source["id"]), str(target["id"])}
    for node in nodes:
        if str(node["id"]) not in pair_ids and _inside(points, node, -_BOX_MARGIN).any():
            return 0.0

    gap = points[~(_inside(points, source, _BOX_MARGIN) | _inside(points, target, _BOX_MARGIN))]
    if len(gap) == 0:
        return 0.0

    normal = np.array([-direction[1], direction[0]])
    offsets = np.arange(-_LINE_HALF_WIDTH, _LINE_HALF_WIDTH + 1)
    band = gap[:, None, :] + offsets[None, :, None] * normal
    return float(_sample(ink, band).any(axis=1).mean())


def _head_score(ink: np.ndarray, source: dict[str, Any], target: dict[str, Any]) -> float:
    """How strongly the line into `target` ends in a filled arrowhead, from 0 to 1.

    The tip may sit on the box border or anywhere between the border and the box centre.
    A match needs ink on both sides of the line and blank flanks outside the triangle, which
    rejects plain lines, box borders and text.
    """
    start, end = _center(source), _center(target)
    length = float(np.hypot(*(end - start)))
    if length < 1.0:
        return 0.0

    direction = (end - start) / length
    tips = start + np.arange(0.0, length + 1.0)[:, None] * direction
    return _match_head(ink, tips[_inside(tips, target, _BOX_MARGIN)], direction)


def _match_head(
    ink: np.ndarray,
    tips: np.ndarray,
    direction: np.ndarray,
    depths: tuple[float, ...] = _HEAD_DEPTHS,
) -> float:
    """Best arrowhead match over candidate tip positions, for an arrow moving along direction."""
    if len(tips) == 0:
        return 0.0

    normal = np.array([-direction[1], direction[0]])
    best = 0.0
    for depth in depths:
        along = np.array([0.6, 0.75, 0.9]) * depth
        filled = 0.65 * along * _HEAD_SLOPE
        flank_along = np.array([0.15, 0.45, 0.75]) * depth
        flank = flank_along * _HEAD_SLOPE + _HEAD_FLANK_GAP

        sides_filled = []
        sides_flank = []
        for side in (-1.0, 1.0):
            inner = (
                tips[:, None, :]
                - along[None, :, None] * direction
                + side * filled[None, :, None] * normal
            )
            outer = (
                tips[:, None, :]
                - flank_along[None, :, None] * direction
                + side * flank[None, :, None] * normal
            )
            sides_filled.append(_sample(ink, inner).mean(axis=1))
            sides_flank.append(_sample(ink, outer).mean(axis=1))

        score = np.minimum(*sides_filled) - np.maximum(*sides_flank)
        best = max(best, float(score.max()))
    return best


def extract_image_features(
    ink: np.ndarray,
    source_node: dict[str, Any],
    target_node: dict[str, Any],
    candidate_nodes: list[dict[str, Any]],
) -> list[float]:
    """Image features for an ordered pair, in IMAGE_FEATURE_NAMES order."""
    return [
        _line_ink(ink, source_node, target_node, candidate_nodes),
        _head_score(ink, source_node, target_node),
        _head_score(ink, target_node, source_node),
    ]


def _match_port_head(ink: np.ndarray, tips: np.ndarray, direction: np.ndarray) -> float:
    """Arrowhead match that also needs the ink to narrow sharply behind the head.

    Connectors that leave one port together spread out like a triangle, but keep widening.
    """
    normal = np.array([-direction[1], direction[0]])
    best = 0.0
    for depth in _PORT_HEAD_DEPTHS:
        reach = math.ceil(depth * _HEAD_SLOPE) + 4
        lateral = np.arange(-reach, reach + 1)

        def width(along: float, lateral: np.ndarray = lateral) -> np.ndarray:
            row = tips - along * direction
            inked = _sample(ink, row[:, None, :] + lateral[None, :, None] * normal)
            return np.where(inked, np.abs(lateral), 0).max(axis=1)

        narrows = width(1.3 * depth) + 1 < width(0.85 * depth)
        best = max(best, _match_head(ink, tips[narrows], direction, depths=(depth,)))
    return best


_STRAIGHT_INK = 0.9  # line ink needed before a pair counts as joined by a straight arrow


def image_features_by_pair(
    ink: np.ndarray, nodes: list[dict[str, Any]]
) -> dict[tuple[str, str], list[float]]:
    """Image features for every ordered pair, in IMAGE_FEATURE_NAMES order.

    Straight arrows are read directly. Ink that no straight arrow explains is then traced, so
    a pair joined by a bent connector gets the values an equivalent straight arrow would get.
    """
    ids = [str(node["id"]) for node in nodes]
    features = {
        (ids[a], ids[b]): extract_image_features(ink, nodes[a], nodes[b], nodes)
        for a in range(len(nodes))
        for b in range(len(nodes))
        if ids[a] != ids[b]
    }

    straight = [
        (a, b)
        for a in range(len(nodes))
        for b in range(a + 1, len(nodes))
        if features.get((ids[a], ids[b]), [0.0])[0] >= _STRAIGHT_INK
    ]
    tracer = ConnectorTracer(ink, [_box(node) for node in nodes], _match_port_head)
    links, spurious = tracer.links(straight)
    joined = set(straight) - spurious
    for a in range(len(nodes)):
        for b in range(len(nodes)):
            if a != b and (min(a, b), max(a, b)) not in joined:
                features[(ids[a], ids[b])][0] = 0.0  # stubs of other connectors, not a line

    for (a, b), port in links.items():
        if (min(a, b), max(a, b)) in joined:
            continue
        back = links[(b, a)].head if (b, a) in links else 0.0
        features[(ids[a], ids[b])] = [1.0, port.head, back]
        if (b, a) not in links:
            features[(ids[b], ids[a])] = [1.0, 0.0, port.head]
    return features
