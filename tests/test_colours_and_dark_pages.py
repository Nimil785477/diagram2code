# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"""Charts in strong colours or on a dark page are read like black ones on white."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from diagram2code.predictors.connector_trace import ConnectorTracer
from diagram2code.vision import extract_labels
from diagram2code.vision.find_bars import find_bars
from diagram2code.vision.preprocess import dark_on_light
from diagram2code.web import api

WHITE, BLACK = (255, 255, 255), (0, 0, 0)


def _arrow(picture, a, b, colour, thick=2) -> None:
    cv2.line(picture, a, b, colour, thick)
    along = np.sign(np.subtract(b, a))
    side = along[::-1]
    base = np.array(b) - 13 * along
    cv2.fillPoly(picture, [np.array([b, base + 6 * side, base - 6 * side])], colour, cv2.LINE_AA)


def _chart(page, line, fills, rim, text, title="") -> np.ndarray:
    """Three steps below each other, a decision, and an arrow from it back to the second step."""
    picture = np.full((720, 460, 3), page, np.uint8)
    for y, fill in zip((90, 230, 590), fills, strict=False):
        cv2.rectangle(picture, (100, y), (280, y + 64), fill, -1)
        cv2.rectangle(picture, (100, y), (280, y + 64), rim or fill, 2)
        cv2.putText(picture, "Lorem", (145, y + 40), 0, 0.8, text, 2, cv2.LINE_AA)
    diamond = np.array([[190, 370], [280, 440], [190, 510], [100, 440]])
    cv2.fillPoly(picture, [diamond], fills[3], cv2.LINE_AA)
    cv2.polylines(picture, [diamond], True, rim or fills[3], 2, cv2.LINE_AA)
    cv2.putText(picture, "Ipsum?", (142, 448), 0, 0.8, text, 2, cv2.LINE_AA)
    for a, b in (((190, 156), (190, 228)), ((190, 296), (190, 368)), ((190, 512), (190, 588))):
        _arrow(picture, a, b, line)
    cv2.line(picture, (282, 440), (380, 440), line, 2)
    cv2.line(picture, (380, 440), (380, 262), line, 2)
    _arrow(picture, (380, 262), (283, 262), line)
    if title:
        cv2.putText(picture, title, (60, 60), 0, 1.7, line, 7, cv2.LINE_AA)
    return picture


COLOURS = [(60, 60, 230), (40, 160, 40), (200, 90, 20), (160, 40, 160)]
GREY = (70, 70, 70)


@pytest.mark.parametrize(
    "chart",
    [
        _chart(WHITE, GREY, COLOURS, None, WHITE),
        _chart((20, 20, 20), WHITE, [(20, 20, 20)] * 4, WHITE, WHITE, "Dog good"),
        _chart((20, 20, 20), WHITE, COLOURS, None, WHITE),
        _chart((64, 64, 64), WHITE, [WHITE] * 4, None, GREY),
        _chart((190, 60, 40), BLACK, [WHITE] * 4, BLACK, BLACK),
        _chart((190, 90, 40), WHITE, [(190, 90, 40)] * 4, WHITE, WHITE),
    ],
    ids=["solid", "dark, title", "dark, solid", "dark, white", "blue, black", "blue, white"],
)
def test_colours_do_not_change_the_flow(chart) -> None:
    flow = api.detect(cv2.imencode(".png", chart)[1].tobytes())["flow"]
    first, second, ask, last = (n["id"] for n in sorted(flow["nodes"], key=lambda n: n["bbox"][1]))
    assert {(e["from"], e["to"]) for e in flow["edges"]} == {
        (first, second),
        (second, ask),
        (ask, last),
        (ask, second),
    }


@pytest.mark.parametrize(("line", "turned"), [(20, False), (250, True)])
def test_strokes_tell_if_a_page_counts_as_dark(line: int, turned: bool) -> None:
    gray = np.full((200, 300), 100, np.uint8)
    cv2.line(gray, (20, 100), (280, 100), line, 3)
    cv2.rectangle(gray, (100, 20), (200, 70), 255 - line, -1)  # says nothing
    assert (dark_on_light(gray)[5, 5] == 155) == turned


def test_a_thick_arrow_is_not_a_bar() -> None:
    gray = np.full((300, 500), 255, np.uint8)
    boxes = [(20.0, 118.0, 100.0, 64.0), (380.0, 118.0, 100.0, 64.0)]
    for x, y, w, h in boxes:
        cv2.rectangle(gray, (int(x), int(y)), (int(x + w), int(y + h)), 0, 2)
    cv2.line(gray, (140, 150), (355, 150), 0, 8)
    for wing in (130, 170):
        cv2.line(gray, (340, wing), (360, 150), 0, 8)
    assert "bar" not in {name for _, name in find_bars(gray, boxes, 64.0)}


def test_a_word_right_after_a_corner_does_not_end_the_arrow() -> None:
    ink = np.zeros((220, 300), bool)
    boxes = [(10.0, 20.0, 100.0, 60.0), (160.0, 130.0, 100.0, 60.0)]
    ink[49:51, 112:211] = True
    ink[49:55, 209:211] = True
    for x in (196, 206, 216):  # three letters
        cv2.rectangle(picture := ink.astype(np.uint8), (x, 60), (x + 7, 74), 1, 1)
        ink = picture > 0
    ink[80:120, 209:211] = True
    head = cv2.fillPoly(ink.astype(np.uint8), [np.array([[210, 129], [204, 116], [216, 116]])], 1)
    links, _ = ConnectorTracer(head > 0, boxes).links([])
    assert set(links) == {(0, 1)}


@pytest.mark.parametrize(
    ("read", "label"),
    [
        ("c=1", "c = 1"),
        ("c=ct]", "c = c + 1"),
        ("i = i + 2", "i = i + 2"),
        ("x>10", "x > 10"),
        ("Total = 0", "Total = 0"),
        ("Is count < 10?", "Is count < 10?"),
        ("Packing & Labelling", "Packing & Labelling"),
        ("a Start", "Start"),
        ("~ - =", ""),
        ("l=|", ""),
    ],
)
def test_short_formulas_are_kept(read: str, label: str) -> None:
    assert api._clean(read) == label


def test_a_clear_answer_wins_over_a_scrap_of_the_arrow(monkeypatch) -> None:
    from diagram2code.schema import Node

    nodes = [Node(0, (150, 20, 100, 60)), Node(1, (20, 220, 100, 60)), Node(2, (280, 220, 100, 60))]
    gray = np.full((300, 400), 255, np.uint8)
    trails = {}
    for target, x in ((1, 70), (2, 330)):
        points = np.array([[x, y] for y in range(80, 220, 3)], float)
        trails[(0, target)] = points
        cv2.line(gray, (x, 80), (x, 190), 0, 2)
        cv2.rectangle(gray, (x + 6, 150), (x + 14, 160), 0, -1)  # a scrap
        cv2.putText(gray, "Yes" if target == 1 else "No", (x + 16, 120), 0, 0.6, 0, 2)
    found = {2: "Yes", 1: "No"}

    def reader(image, _mode, _least_sure):
        ink = image < 128
        wide = np.ptp(np.flatnonzero(ink.any(axis=0))) / np.ptp(np.flatnonzero(ink.any(axis=1)))
        return "4" if wide < 1.1 else found[2] if wide > 1.9 else found[1]

    monkeypatch.setattr(extract_labels, "read_with", reader)
    labels = extract_labels.extract_edge_labels(gray, nodes, list(trails), trails)
    assert labels == {(0, 1): "Yes", (0, 2): "No"}
