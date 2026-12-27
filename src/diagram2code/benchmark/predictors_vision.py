# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from diagram2code.benchmark.predictor import PredGraph
from diagram2code.vision.detect_edges import detect_edges
from diagram2code.vision.detect_nodes import detect_nodes
from diagram2code.vision.preprocess import preprocess_image


@dataclass(frozen=True)
class VisionPredictor:
    """Adapter: image -> PredGraph, from the picture alone, as the CLI and the web app do."""

    out_dir: str | Path | None = None

    def __call__(self, image_path: Path) -> PredGraph:
        with tempfile.TemporaryDirectory(prefix="diagram2code_pre_") as scratch:
            keep = self.out_dir is not None
            pre = preprocess_image(image_path, self.out_dir if keep else scratch, write_debug=keep)
        nodes = detect_nodes(pre.image_gray)
        edges = detect_edges(pre.image_gray, nodes)
        return PredGraph(
            nodes=[{"id": n.id, "bbox": list(n.bbox)} for n in nodes],
            edges=[{"from": str(u), "to": str(v)} for u, v in edges],
        )
