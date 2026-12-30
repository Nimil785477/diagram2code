# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Tell which flowchart symbol a node is drawn with."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from diagram2code.vision.find_bars import solid_shape
from diagram2code.vision.node_model import views
from diagram2code.vision.preprocess import fine_ink, is_paper, page_color

SIDE = 32  # px, side of the view the model gets
MARGIN = 0.12  # part of the box shown around it on each side
INPUTS = SIDE * SIDE + 3

# Shapes in nearly every chart. A rare one has to be clear before it is believed.
_USUAL = {"process", "round", "terminator", "oval", "circle", "decision", "data"}
_MARK = 0.5  # short side of a bar or dot next to that of a usual node, at most
# Boxes that differ only in their corners. The size of a corner is a part of the short side.
BOXES = {"process", "round", "terminator"}
_ROUND = {"circle", "oval", "reel"}  # told apart by their width, and the tail of a reel
_SQUARE = 0.09  # below this a corner is square
_PILL = (0.27, 0.33)  # between these the model tells a rounded box from a pill
_UNEVEN = 0.12  # difference between the corners of one box, at most
_VISIBLE = 14  # levels between the page and an outline or fill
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
    named = [_by_width(shapes[i], box) for i, box in zip(score.argmax(axis=1), boxes, strict=True)]
    if not is_paper(gray):
        named = [
            _by_corners(gray, box, shape) if shape in BOXES else shape
            for shape, box in zip(named, boxes, strict=True)
        ]
    # A box in a dark colour is solid too, but not as thin as a bar.
    usual = float(np.percentile([min(box[2:]) for box in boxes], 75))
    small = [min(box[2:]) < _MARK * usual or len(boxes) < 3 for box in boxes]
    named = [
        (solid_shape(gray, box) if thin else None) or shape
        for shape, box, thin in zip(named, boxes, small, strict=True)
    ]
    if "circle" in named:
        ink = fine_ink(gray)
        named = [
            "reel" if shape == "circle" and _has_tail(ink, box) else shape
            for shape, box in zip(named, boxes, strict=True)
        ]
    return named


def how_sure(seen: np.ndarray, named: list[str]) -> np.ndarray:
    """How sure the model is of these names, from 0 to 1. Rules that measure a box are."""
    shapes, layers = _model()
    score = logits(layers, seen)
    share = np.exp(score - score.max(axis=1, keepdims=True))
    share /= share.sum(axis=1, keepdims=True)
    # The model does not have to tell apart what is measured.
    alike = [next((group for group in (BOXES, _ROUND) if name in group), {name}) for name in named]
    return np.array(
        [
            sum(row[shapes.index(name)] for name in group if name in shapes)
            for row, group in zip(share, alike, strict=True)
        ]
    )


def _by_corners(gray: np.ndarray, box, shape: str) -> str:
    """Square, rounded or pill, by the size of its corners."""
    radius = corner_of(gray, box)
    if radius is None:
        return shape
    if radius < _SQUARE:
        return "process"
    if shape != "process" and _PILL[0] < radius < _PILL[1]:
        return shape
    return "round" if radius < np.mean(_PILL) else "terminator"


def corner_of(gray: np.ndarray, box) -> float | None:
    """
    How far in from each corner of a box its outline is met, as a part of the short side.

    None if the corners differ or cannot be measured.
    """
    x, y, w, h = (float(v) for v in box)
    room = 0.12 * min(w, h) + 2
    left, top = int(max(x - room, 0)), int(max(y - room, 0))
    part = gray[top : int(y + h + room) + 1, left : int(x + w + room) + 1]
    page = int(page_color(gray)[0])
    drawn = np.abs(part.astype(np.int16) - page) > _VISIBLE
    rows, columns = _straight_sides(drawn), _straight_sides(drawn.T)
    if rows is None or columns is None:
        return None
    side = min(rows[1] - rows[0], columns[1] - columns[0]) + 1
    ways_in = []
    for row, down in ((rows[0], 1), (rows[1], -1)):
        for column, right in ((columns[0], 1), (columns[1], -1)):
            steps = np.arange(side // 2)
            met = np.flatnonzero(drawn[row + down * steps, column + right * steps])
            ways_in.append((met[0] if len(met) else side) / side / (1 - 0.5**0.5))
    if np.ptp(ways_in) > _UNEVEN:  # drawn by hand, or something lies over a corner
        return None
    return float(np.median(ways_in))


def _straight_sides(drawn: np.ndarray) -> tuple[int, int] | None:
    """First and last row that is drawn between the corners and the middle, where arrows are."""
    wide = drawn.shape[1]
    parts = [slice(int(a * wide), int(b * wide) + 1) for a, b in ((0.22, 0.36), (0.64, 0.78))]
    full = np.concatenate([drawn[:, part] for part in parts], axis=1).mean(axis=1) > 0.6
    found = np.flatnonzero(full)
    return (int(found[0]), int(found[-1])) if len(found) > 1 else None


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
