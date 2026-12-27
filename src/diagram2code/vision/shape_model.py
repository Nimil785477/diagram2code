# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Tell which flowchart symbol a node is drawn with."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from diagram2code.vision.find_bars import solid_shape
from diagram2code.vision.node_model import views
from diagram2code.vision.preprocess import fine_ink, is_paper

SIDE = 32  # px, side of the view the model gets
MARGIN = 0.12  # part of the box shown around it on each side
INPUTS = SIDE * SIDE + 3

# Shapes in nearly every chart. A rare one has to be clear before it is believed.
_USUAL = {"process", "round", "terminator", "oval", "circle", "decision", "data"}
_HEAD_START = 1.5  # added to the score of a usual shape on a photo, as a logarithm


@lru_cache(maxsize=1)
def _model() -> tuple[list[str], list[np.ndarray]]:
    """Names of the shapes, and hidden weights, hidden bias, output weights, output bias."""
    data = json.loads(Path(__file__).with_name("shape_model.json").read_text("utf-8"))
    names = ("hidden_weights", "hidden_bias", "output_weights", "output_bias")
    layers = [np.array(data[name], dtype=np.float32) for name in names]
    if layers[0].shape[1] != INPUTS or layers[2].shape[1] != len(data["shapes"]):
        raise ValueError("shape model has the wrong shape")
    return data["shapes"], [layers[0].T, *layers[1:]]


def logits(layers: list[np.ndarray], inputs: np.ndarray) -> np.ndarray:
    hidden = np.maximum(inputs @ layers[0] + layers[1], 0.0)
    return hidden @ layers[2] + layers[3]


def read_shapes(gray: np.ndarray, boxes: list) -> list[str]:
    """The name of the symbol in every box, such as "process" or "decision"."""
    if not len(boxes):
        return []
    shapes, layers = _model()
    score = logits(layers, views(gray, np.array(boxes, np.float32), SIDE, MARGIN))
    start = _HEAD_START if is_paper(gray) else 0.0
    score += np.array([start if shape in _USUAL else 0.0 for shape in shapes])
    named = [
        solid_shape(gray, box) or _by_width(shapes[i], box)
        for i, box in zip(score.argmax(axis=1), boxes, strict=True)
    ]
    if "circle" in named:
        ink = fine_ink(gray)
        named = [
            "reel" if shape == "circle" and _has_tail(ink, box) else shape
            for shape, box in zip(named, boxes, strict=True)
        ]
    return named


def _has_tail(ink: np.ndarray, box) -> bool:
    """True if a level line runs from the foot of a circle to the right, as on a tape reel."""
    x, y, w, h = box
    reach = max(round(0.08 * h), 2)
    rows = ink[max(int(y + h) - reach, 0) : int(y + h) + reach + 1]
    tail = rows[:, int(x + 0.62 * w) : int(x + 1.18 * w)]
    beyond = rows[:, int(x + 1.7 * w) : int(x + 1.9 * w)]
    return tail.shape[1] > 6 and tail.any(axis=0).mean() > 0.95 and not beyond.any()


def _by_width(shape: str, box) -> str:
    """The view of a box is always square, so a circle and an oval look alike in it."""
    if shape in ("circle", "oval"):
        return "circle" if max(box[2:]) <= 1.15 * min(box[2:]) else "oval"
    return shape
