"""Flowchart symbols are found and named, on charts the model has never seen."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from diagram2code.vision.detect_nodes import detect_nodes
from diagram2code.vision.shape_model import read_shapes
from diagram2code.web.look import SHAPES

ROOT = Path(__file__).parents[1]
MODEL = ROOT / "src/diagram2code/vision/shape_model.json"


def test_the_app_can_draw_every_shape_the_model_knows() -> None:
    known = json.loads(MODEL.read_text(encoding="utf-8"))["shapes"]
    assert len(known) == 30
    assert set(known) <= set(SHAPES)
    code = (ROOT / "src/diagram2code/web/static/shapes.js").read_text(encoding="utf-8")
    assert all(f'case "{shape}"' in code for shape in SHAPES if shape != "process")


@pytest.mark.parametrize(("folder", "least"), [("symbols", 0.88), ("symbols_by_hand", 0.78)])
def test_unseen_symbols_are_found_and_named(folder: str, least: float) -> None:
    charts = sorted((Path(__file__).parent / "fixtures" / folder).glob("*.json"))
    assert len(charts) == 12
    total = found = named = 0
    for chart in charts:
        picture = next(p for p in chart.parent.glob(f"{chart.stem}.*") if p != chart)
        gray = cv2.imread(str(picture), cv2.IMREAD_GRAYSCALE)
        boxes = np.array([node.bbox for node in detect_nodes(gray)], float).reshape(-1, 4)
        names = read_shapes(gray, boxes)
        for node in json.loads(chart.read_text(encoding="utf-8"))["nodes"]:
            x, y, w, h = node["bbox"]
            away = np.hypot(
                boxes[:, 0] + boxes[:, 2] / 2 - x - w / 2, boxes[:, 1] + boxes[:, 3] / 2 - y - h / 2
            )
            total += 1
            if len(away) and away.min() < 0.3 * min(w, h):
                found += 1
                named += names[int(away.argmin())] == node["shape"]
    assert found >= 0.95 * total
    assert named >= least * total
