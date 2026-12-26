from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from diagram2code.predictors.learned import LearnedPredictor
from diagram2code.schema import Node
from diagram2code.vision.preprocess import fine_ink

_NODE_SIDE = 62.0  # typical short side of a node in the training diagrams, in px
_LINE_WIDTH = 2.6


def detect_edges(
    gray: np.ndarray,
    nodes: list[Node],
    debug_path: str | Path | None = None,
) -> list[tuple[int, int]]:
    """
    Directed edges between detected nodes, as (source_id, target_id).

    Expects the grayscale image from preprocessing: dark strokes on a light background.
    Follows straight, bent and crossing connectors, also when they touch or enter a node.
    """
    by_id = {str(node.id): node for node in nodes}
    scale = _reading_scale(gray, nodes)
    image = gray
    if scale < 1.0:
        image = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    boxes = [
        {"id": key, "bbox": [value * scale for value in node.bbox]} for key, node in by_id.items()
    ]
    found = LearnedPredictor().predict_edges(boxes, fine_ink(image)) if boxes else []
    edges = sorted((by_id[e["from"]].id, by_id[e["to"]].id) for e in found)

    if debug_path is not None:
        debug_path = Path(debug_path)
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_path), _draw(gray, nodes, edges))
    return edges


def _reading_scale(gray: np.ndarray, nodes: list[Node]) -> float:
    """Shrink images so nodes, lines and arrowheads have about the size the model expects."""
    if not nodes:
        return 1.0
    scale = 1.0
    typical = float(np.median([min(node.bbox[2], node.bbox[3]) for node in nodes]))
    if typical > 1.4 * _NODE_SIDE:
        scale = _NODE_SIDE / typical

    thickness = _line_thickness(gray, nodes)
    if thickness > 1.6 * _LINE_WIDTH:  # a thick line would look like one long arrowhead
        scale = min(scale, _LINE_WIDTH / thickness)
    return scale


def _line_thickness(gray: np.ndarray, nodes: list[Node]) -> float:
    lines = fine_ink(gray).astype(np.uint8)
    for x, y, w, h in (node.bbox for node in nodes):
        lines[max(y - 4, 0) : y + h + 5, max(x - 4, 0) : x + w + 5] = 0
    depth = cv2.distanceTransform(lines, cv2.DIST_L2, 3)
    ridge = depth[(depth > 0) & (depth >= cv2.dilate(depth, np.ones((3, 3), np.uint8)))]
    return 2.0 * float(np.median(ridge)) - 1.0 if ridge.size else 0.0


def _draw(gray: np.ndarray, nodes: list[Node], edges: list[tuple[int, int]]) -> np.ndarray:
    from diagram2code.vision.detect_shapes import draw_nodes_on_image

    out = draw_nodes_on_image(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), nodes)
    centers = {n.id: (n.bbox[0] + n.bbox[2] // 2, n.bbox[1] + n.bbox[3] // 2) for n in nodes}
    for source, target in edges:
        cv2.arrowedLine(out, centers[source], centers[target], (0, 0, 255), 2, tipLength=0.1)
    return out
