from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from diagram2code.predictors.arrowhead import fill_hollow_heads, head_score
from diagram2code.predictors.image_evidence import image_features_by_pair, read_connectors
from diagram2code.vision.preprocess import fine_ink, is_paper

A, B = (20, 70, 80, 60), (260, 70, 80, 60)
NODES = [{"id": "a", "bbox": list(A)}, {"id": "b", "bbox": list(B)}]


def _picture(head: str, *, gap: tuple[int, int] | None = None) -> np.ndarray:
    """An arrow from a to b, drawn large and reduced."""
    k = 4
    img = np.full((200 * k, 360 * k), 255, np.uint8)
    for x, y, w, h in (A, B):
        cv2.rectangle(img, (x * k, y * k), ((x + w) * k, (y + h) * k), 0, 2 * k)
    tip = np.array([259.0, 100.0])
    length = 20 if head == "hollow" else 10
    wing = length * math.tan(math.radians(28))
    points = np.array([tip, tip + (-length, wing), tip + (-length, -wing)])
    corners = np.rint(points * k).astype(np.int32)
    stop = 259 - (0 if head == "open" else length)
    cv2.line(img, (100 * k, 100 * k), (stop * k, 100 * k), 0, 2 * k)
    if head == "filled":
        cv2.fillPoly(img, [corners], 0)
    elif head == "hollow":
        cv2.polylines(img, [corners], True, 0, 2 * k)
    else:
        cv2.polylines(img, [corners[[1, 0, 2]]], False, 0, 2 * k)
    if gap:
        img[:, gap[0] * k : gap[1] * k] = 255
        cv2.putText(img, "Yes", (gap[0] * k + 12, 108 * k), 0, 0.7 * k, 0, 6)
    return cv2.resize(img, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("head", ["filled", "open", "hollow"])
def test_the_end_with_the_arrowhead_scores_higher(head: str) -> None:
    ink = fine_ink(_picture(head))
    fill_hollow_heads(ink, [A, B])
    at_head = head_score(ink, np.array([254.0, 100.0]), np.array([-1.0, 0.0]), 0, 20)
    at_tail = head_score(ink, np.array([106.0, 100.0]), np.array([1.0, 0.0]), 0, 20)
    assert at_head > 0.5
    assert at_tail < 0.2


def _arrows(gray: np.ndarray, nodes=NODES) -> set[tuple[str, str]]:
    features = read_connectors(gray, nodes)
    return {pair for pair, (line, head, tail) in features.items() if line and head > tail}


@pytest.mark.parametrize("head", ["filled", "open"])
def test_an_arrow_interrupted_by_its_label_is_one_arrow(head: str) -> None:
    assert _arrows(_picture(head, gap=(155, 200))) == {("a", "b")}


def test_ruled_paper_is_not_read_as_connectors() -> None:
    gray = _picture("filled")
    for y in (88, 112, 40, 160):
        for x0, x1 in ((0, 19), (102, 258), (342, 360)):  # the boxes hide the paper
            gray[y, x0:x1] = np.minimum(gray[y, x0:x1], 120)
    nodes = [*NODES, {"id": "c", "bbox": [150, 140, 60, 40]}]
    assert _arrows(gray, nodes) == {("a", "b")}


def test_a_line_that_only_passes_a_box_does_not_belong_to_it() -> None:
    gray = _picture("filled")
    cv2.rectangle(gray, (150, 105), (210, 145), 0, 2)
    nodes = [*NODES, {"id": "c", "bbox": [150, 105, 60, 40]}]
    ink = fine_ink(gray)
    features = image_features_by_pair(ink, nodes)
    assert all(value[0] == 0.0 for pair, value in features.items() if "c" in pair)
    assert features[("a", "b")][1] > features[("a", "b")][2]


def test_paper_is_told_from_a_drawing() -> None:
    drawing = _picture("filled")
    noise = np.random.default_rng(0).normal(0, 6, drawing.shape)
    photo = np.clip(drawing * 0.7 + noise + np.linspace(0, 50, 360), 0, 255).astype(np.uint8)
    assert not is_paper(drawing)
    assert is_paper(photo)
    assert _arrows(photo) == {("a", "b")}
