"""Flowchart symbols are found and named, on charts from our own generator."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from diagram2code.vision.detect_nodes import detect_nodes
from diagram2code.vision.shape_model import read_shapes
from diagram2code.web.look import SHAPES

SCRIPTS = Path(__file__).parents[1] / "scripts"


@pytest.fixture(scope="module")
def charts():
    sys.path.insert(0, str(SCRIPTS))
    try:
        import build_shape_dataset
    finally:
        sys.path.remove(str(SCRIPTS))
    return build_shape_dataset


def test_the_app_can_draw_every_shape_the_model_knows(charts) -> None:
    assert set(charts.SHAPES) <= set(SHAPES)
    drawn = Path(__file__).parents[1] / "src/diagram2code/web/static/shapes.js"
    code = drawn.read_text(encoding="utf-8")
    assert all(f'case "{shape}"' in code for shape in SHAPES if shape != "process")


@pytest.mark.parametrize(("by_hand", "least"), [(False, 0.88), (True, 0.78)])
def test_unseen_symbols_are_found_and_named(charts, by_hand: bool, least: float) -> None:
    total = found = named = 0
    for seed in range(
        2_000_000, 2_000_012
    ):  # training uses seeds from 0, validation from 1,000,000
        picture, graph, shapes = charts.chart(seed, by_hand)
        gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        boxes = np.array([node.bbox for node in detect_nodes(gray)], float).reshape(-1, 4)
        names = read_shapes(gray, boxes)
        for node in graph["nodes"]:
            x, y, w, h = node["bbox"]
            away = np.hypot(
                boxes[:, 0] + boxes[:, 2] / 2 - x - w / 2, boxes[:, 1] + boxes[:, 3] / 2 - y - h / 2
            )
            total += 1
            if len(away) and away.min() < 0.3 * min(w, h):
                found += 1
                named += names[int(away.argmin())] == shapes[node["id"]]
    assert found >= 0.95 * total
    assert named >= least * total
