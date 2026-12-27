# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Find nodes by trying every closed shape and asking a small model which ones are nodes.

Hand-drawn outlines have gaps, touch the writing in them and are crossed by arrows, so no single
rule finds them. Many simple searches together do: `candidates` returns far too many boxes, but
nearly every node is among them. `scores` then looks at a small view of each box. The outline is
always at the same place in that view, which a two-layer network learns to recognise.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from diagram2code.vision.preprocess import is_paper, on_blank_paper

# Boxes are rows of x, y, width, height in pixels of the picture.

_READINGS = ((600, True), (1100, True), (1700, False))  # px, long side; look for solid blobs too
_VIEW_READING = 1400  # px, long side of the picture the views are cut from
_CUTS = (0.6, 1.0)  # where to cut between paper and pen, 1.0 being half way
_GAPS = (1, 5, 9)  # px, gaps in outlines that are closed
_WALLS = (5, 9)  # px, writing between two parts of the same node that is bridged
_BLOBS = (9, 15, 23)  # px, strokes this close together become one solid shape
_THREADS = (7, 13, 21)  # px, connectors up to this width are then taken off it
_LARGEST = 0.6  # part of the width or height of the picture
_WIDEST = 0.95  # part of the width that a box may take up if it is not high
_FLAT = 0.25  # part of the height up to which it is not
_MAX_ASPECT = 12

VIEW = 24  # px, side of a view
_MARGIN = 0.25  # part of the box shown around it on each side
_TYPICAL = 0.06  # short side of a node next to the long side of the picture
INPUTS = VIEW * VIEW + 3

_FAINT_EDGE = 0.6  # how strongly a view shows the edge of a filled shape, 1.0 being a pen stroke

_FAINTEST = 24  # levels between the paper and the lightest outline worth a look
_MORE_INK = 1.25  # how much more ink such a look must show
_MIN_SCORE = -0.5
_SHARED = 0.5  # part of the smaller box above which two boxes are one node


@lru_cache(maxsize=2)
def _model(paper: bool) -> list[np.ndarray]:
    """
    Hidden weights, hidden bias, output weights, output bias.

    Photos and scans have an output of their own, because there writing looks more like symbols.
    """
    data = json.loads(Path(__file__).with_name("node_model.json").read_text("utf-8"))
    output = "photo_output" if paper else "output"
    names = ("hidden_weights", "hidden_bias", f"{output}_weights", f"{output}_bias")
    layers = [np.array(data[name], dtype=np.float32) for name in names]
    if layers[0].shape != (len(layers[1]), INPUTS):
        raise ValueError("node model has the wrong shape")
    return [layers[0].T, *layers[1:]]


def _resized(gray: np.ndarray, long_side: int) -> tuple[np.ndarray, float]:
    scale = long_side / max(gray.shape)
    smooth = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=smooth), scale


def _darkness(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """How much darker each pixel is than the paper around it, and half way to the pen."""
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    darkness = cv2.subtract(cv2.GaussianBlur(paper, (31, 31), 0), gray)
    marks = darkness[darkness > 12]
    if marks.size == 0:
        return darkness, 0.0
    split, _ = cv2.threshold(marks.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return darkness, float(split)


def _outline_of_fill(gray: np.ndarray) -> np.ndarray:
    """Where a flat colour meets the background."""
    return cv2.morphologyEx(cv2.Canny(on_blank_paper(gray), 40, 80), cv2.MORPH_CLOSE, _square(3))


def _fills(gray: np.ndarray) -> np.ndarray:
    """Solid patches in another shade than the background. Some shapes have no outline."""
    background = int(np.bincount(gray.ravel(), minlength=256).argmax())
    other = (cv2.absdiff(gray, np.full_like(gray, background)) > 12).astype(np.uint8)
    return cv2.morphologyEx(other, cv2.MORPH_OPEN, _square(_THREADS[-1]))


def _regions(mask: np.ndarray, connectivity: int, smallest: int) -> tuple[np.ndarray, np.ndarray]:
    """Labels, and the boxes and areas of all regions that could be a node."""
    height, width = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=connectivity)
    w, h = stats[:, 2], stats[:, 3]
    fits = (np.minimum(w, h) >= smallest) & (h <= _LARGEST * height)
    # In a narrow picture of one column the boxes take up most of its width.
    fits &= (w <= _LARGEST * width) | (w <= _WIDEST * width) & (h <= _FLAT * height)
    fits &= np.maximum(w, h) < _MAX_ASPECT * np.minimum(w, h)
    fits[0] = False
    return labels, np.where(fits[:, None], stats, 0)


def _boxes(stats: np.ndarray, rim: int = 0) -> np.ndarray:
    kept = stats[stats[:, 4] > 40, :4].astype(np.float32)
    return kept + np.array([-rim, -rim, 2 * rim, 2 * rim], np.float32)


def _square(side: int) -> np.ndarray:
    return np.ones((side, side), np.uint8)


def _search(ink: np.ndarray, blobs: bool) -> list[np.ndarray]:
    found = []
    for gap in _GAPS:
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
        empty = 1 - cv2.morphologyEx(ink, cv2.MORPH_CLOSE, disc)
        # Areas enclosed by strokes ...
        labels, stats = _regions(empty, 4, 7)
        found.append(_boxes(stats, rim=2))
        # ... and neighbouring ones together, for writing or a cross that divides a node.
        _, every = _regions(empty, 4, 1)
        inside = (every[:, 4] > 25)[labels].astype(np.uint8)
        for wall in _WALLS:
            joined = cv2.morphologyEx(inside, cv2.MORPH_CLOSE, _square(wall))
            for part in (joined, cv2.morphologyEx(joined, cv2.MORPH_OPEN, _square(9))):
                found.append(_boxes(_regions(part, 8, 9)[1], rim=2))
    for reach in _BLOBS if blobs else ():
        solid = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, _square(reach))
        for thread in _THREADS:
            body = cv2.morphologyEx(solid, cv2.MORPH_OPEN, _square(thread))
            found.append(_boxes(_regions(body, 8, 9)[1]))
    return found


def _distinct(boxes: np.ndarray) -> np.ndarray:
    """One of every group of almost equal boxes."""
    step = 2 ** np.round(np.log2(np.maximum(0.09 * boxes[:, 2:].min(axis=1), 1.0)))
    corners = np.concatenate([boxes[:, :2], boxes[:, :2] + boxes[:, 2:]], axis=1)
    key = np.column_stack([step, np.round(corners / step[:, None])])
    _, first = np.unique(key, axis=0, return_index=True)
    return boxes[np.sort(first)]


def candidates(gray: np.ndarray) -> np.ndarray:
    """Boxes of everything that might be a node, a few hundred to a few thousand."""
    found = [np.zeros((0, 4), np.float32)]
    for long_side, blobs in _READINGS:
        small, scale = _resized(gray, long_side)
        darkness, split = _darkness(small)
        if split == 0.0:
            continue
        inks = [(darkness > cut * split).astype(np.uint8) for cut in _CUTS]
        if not is_paper(gray):
            # Outlines much lighter than the arrows are lost next to them.
            faint = (darkness > _FAINTEST).astype(np.uint8)
            if faint.sum() > _MORE_INK * inks[int(np.argmin(_CUTS))].sum():
                inks.append(faint)
        for ink in inks:
            found += [boxes / scale for boxes in _search(ink, blobs)]
        if not is_paper(gray):
            found.append(_boxes(_regions(_fills(small), 8, 9)[1]) / scale)
    boxes = np.concatenate(found)
    if not len(boxes):
        return boxes
    unit = max(gray.shape) / 1000
    return _distinct(boxes / unit) * unit


def views(
    gray: np.ndarray, boxes: np.ndarray, side: int = VIEW, margin: float = _MARGIN
) -> np.ndarray:
    """What the model sees of each box: the ink in and around it, its shape and its size."""
    picture, scale = _resized(gray, _VIEW_READING)
    darkness, split = _darkness(picture)
    ink = np.clip(darkness.astype(np.float32) / (1.6 * max(split, 1.0)), 0, 1)
    if not is_paper(gray):
        ink = np.maximum(ink, _FAINT_EDGE * (_outline_of_fill(picture) > 0))
    # Halved by the darkest of four pixels, or thin strokes would fade from views of large boxes.
    levels = [np.rint(255 * ink).astype(np.uint8)]
    for _ in range(4):
        last = levels[-1]
        height, width = (max(side // 2 * 2, 1) for side in last.shape)
        darkest = cv2.dilate(last, _square(2), anchor=(0, 0))
        levels.append(darkest[0:height:2, 0:width:2])

    along = ((np.arange(side) + 0.5) / side * (1 + 2 * margin) - margin).astype(np.float32)
    out = np.empty((len(boxes), side * side + 3), np.float32)
    for i, (x, y, w, h) in enumerate(boxes * scale):
        shrink = max(min(w, h) * (1 + 2 * margin) / side, 1.0)
        level = min(int(np.log2(shrink)), len(levels) - 1)
        columns = np.tile((x + along * w) / 2**level, (side, 1)).astype(np.float32)
        rows = np.tile((y + along * h) / 2**level, (side, 1)).T.astype(np.float32)
        out[i, :-3] = cv2.remap(levels[level], columns, rows, cv2.INTER_LINEAR).ravel()
    out[:, :-3] /= 255.0
    w, h = np.maximum(boxes[:, 2], 1e-3), np.maximum(boxes[:, 3], 1e-3)
    size = np.log(np.minimum(w, h) / max(gray.shape) / _TYPICAL)
    out[:, -3:] = np.column_stack([np.log(w / h) / 1.5, size, size**2 / 2])
    return out


def logit(layers: list[np.ndarray], inputs: np.ndarray) -> np.ndarray:
    hidden = np.maximum(inputs @ layers[0] + layers[1], 0.0)
    return hidden @ layers[2] + layers[3]


def pick(boxes: np.ndarray, score: np.ndarray, least: float = _MIN_SCORE) -> np.ndarray:
    """The best boxes that do not cover each other, each averaged with its near twins."""
    order = np.flatnonzero(score > least)
    order = order[np.argsort(-score[order], kind="stable")]
    boxes, score = boxes[order], score[order]
    low, high = boxes[:, :2], boxes[:, :2] + boxes[:, 2:]
    area = boxes[:, 2] * boxes[:, 3]
    free = np.ones(len(boxes), bool)
    kept = []
    for i in range(len(boxes)):
        if not free[i]:
            continue
        shared = np.clip(np.minimum(high, high[i]) - np.maximum(low, low[i]), 0, None).prod(axis=1)
        free &= shared <= _SHARED * np.minimum(area, area[i])
        twins = shared > 0.85 * (area + area[i] - shared)
        twins[i] = True
        kept.append(np.average(boxes[twins], axis=0, weights=1 / (1 + np.exp(-score[twins]))))
    return np.array(kept, np.float32).reshape(-1, 4)


def likely_nodes(gray: np.ndarray) -> np.ndarray:
    """Boxes of the nodes in a picture with dark strokes on a light background."""
    boxes = candidates(gray)
    if not len(boxes):
        return boxes
    return pick(boxes, logit(_model(is_paper(gray)), views(gray, boxes)))


def node_scores(gray: np.ndarray, boxes: list) -> list[float]:
    """How sure the model is that each box is a node, 0 being undecided."""
    if not boxes:
        return []
    return logit(_model(is_paper(gray)), views(gray, np.array(boxes, np.float32))).tolist()
