# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from diagram2code.predictors.learned import LearnedPredictor
from diagram2code.schema import Node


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
    boxes = [{"id": key, "bbox": list(node.bbox)} for key, node in by_id.items()]
    found = LearnedPredictor().predict_edges(boxes, gray) if boxes else []
    edges = sorted((by_id[e["from"]].id, by_id[e["to"]].id) for e in found)

    if debug_path is not None:
        debug_path = Path(debug_path)
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_path), _draw(gray, nodes, edges))
    return edges


def _draw(gray: np.ndarray, nodes: list[Node], edges: list[tuple[int, int]]) -> np.ndarray:
    from diagram2code.vision.detect_shapes import draw_nodes_on_image

    out = draw_nodes_on_image(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), nodes)
    centers = {n.id: (n.bbox[0] + n.bbox[2] // 2, n.bbox[1] + n.bbox[3] // 2) for n in nodes}
    for source, target in edges:
        cv2.arrowedLine(out, centers[source], centers[target], (0, 0, 255), 2, tipLength=0.1)
    return out
