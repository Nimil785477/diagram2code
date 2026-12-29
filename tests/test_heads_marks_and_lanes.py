# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"""Arrowheads on thick lines and at solid symbols, marks that are no steps, lanes, and stubs."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from diagram2code.schema import Node
from diagram2code.vision.shape_model import read_shapes
from diagram2code.vision.trace_arrows import trace_arrows
from diagram2code.vision.word_boxes import find_word_boxes
from diagram2code.web import api

BLACK, WHITE = (40, 40, 40), (255, 255, 255)
COLUMN = [(200, y, 180, 60) for y in (30, 170, 310, 450)]
SIDE = (480, 310, 160, 60)


@pytest.fixture(autouse=True)
def _no_reader(monkeypatch):
    monkeypatch.setattr(api, "_labels", lambda *_: {})


def _step(picture, box, fill=WHITE, rim=BLACK, diamond=False) -> None:
    x, y, w, h = box
    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    if diamond:
        corners = [(x + w // 2, y), (x + w, y + h // 2), (x + w // 2, y + h), (x, y + h // 2)]
    cv2.fillPoly(picture, [np.array(corners)], fill, cv2.LINE_AA)
    cv2.polylines(picture, [np.array(corners)], True, rim, 2, cv2.LINE_AA)


def _arrow(picture, points, thick=2, head=12, color=BLACK) -> None:
    points = np.array(points)
    way = np.sign(points[-1] - points[-2])
    base, side = points[-1] - head * way, way[::-1]
    line = np.array([*points[:-1], base + way * 2])
    cv2.polylines(picture, [line], False, color, thick)
    wings = [points[-1], base + round(0.5 * head) * side, base - round(0.5 * head) * side]
    cv2.fillPoly(picture, [np.array(wings)], color, cv2.LINE_AA)


def _read(picture: np.ndarray, boxes: list) -> tuple[int, set[tuple[int, int]]]:
    """How many steps were found, and the arrows by the numbers of their steps."""
    flow = api.detect(cv2.imencode(".png", picture)[1].tobytes())["flow"]

    def number(node) -> int:
        x, y, w, h = node["bbox"]
        at = [np.hypot(a + c / 2 - x - w / 2, b + d / 2 - y - h / 2) for a, b, c, d in boxes]
        return int(np.argmin(at))

    names = {node["id"]: number(node) for node in flow["nodes"]}
    return len(names), {(names[e["from"]], names[e["to"]]) for e in flow["edges"]}


CHAIN = {(0, 1), (1, 2), (2, 3), (2, 4)}


@pytest.mark.parametrize("upwards", [False, True], ids=["down", "up"])
@pytest.mark.parametrize("thick, head", [(12, 23), (6, 30)], ids=["small", "large"])
def test_arrowheads_on_thick_lines(upwards, thick, head):
    picture = np.full((560, 720, 3), 255, np.uint8)
    for y in (90, 230, 370):
        _arrow(picture, [(290, y), (290, y + 80)], thick=thick, head=head)
    _arrow(picture, [(380, 340), (480, 340)], thick=thick, head=head)
    boxes = [*COLUMN, SIDE]
    if upwards:
        picture = picture[::-1].copy()
        boxes = [(x, 560 - y - h, w, h) for x, y, w, h in boxes]
    for box in boxes:
        _step(picture, box)
    assert _read(picture, boxes) == (5, CHAIN)


@pytest.mark.parametrize("fill", [(30, 30, 30), (120, 90, 20), (60, 40, 150)])
def test_the_tip_of_a_solid_diamond_is_no_arrowhead(fill):
    picture = np.full((560, 720, 3), 255, np.uint8)
    boxes = [*COLUMN, SIDE]
    for i, box in enumerate(boxes):
        _step(picture, box, fill, fill, diamond=i == 2)
        x, y, w, h = box
        cv2.putText(picture, "Check", (x + w // 2 - 28, y + h // 2 + 6), 0, 0.6, WHITE, 1)
    for y in (90, 230, 370):
        _arrow(picture, [(290, y), (290, y + 80)])
    _arrow(picture, [(380, 340), (480, 340)])
    assert _read(picture, boxes) == (5, CHAIN)


def test_a_logo_is_no_step():
    picture = np.full((560, 720, 3), 255, np.uint8)
    for y in (90, 230, 370):
        _arrow(picture, [(290, y), (290, y + 80)])
    for box in COLUMN:
        _step(picture, box)
    _step(picture, (16, 14, 30, 30), diamond=True)
    assert _read(picture, COLUMN) == (4, {(0, 1), (1, 2), (2, 3)})


def test_the_names_of_lanes_are_no_steps():
    picture = np.full((480, 900, 3), 255, np.uint8)
    for y in (0, 160, 320):
        cv2.rectangle(picture, (10, y + 4), (890, y + 164), BLACK, 2)
        cv2.line(picture, (70, y + 4), (70, y + 164), BLACK, 2)
    boxes = [(120, 50, 150, 60), (360, 210, 150, 60), (640, 370, 150, 60)]
    for box in boxes:
        _step(picture, box)
    _arrow(picture, [(270, 80), (435, 80), (435, 210)])
    _arrow(picture, [(510, 240), (715, 240), (715, 370)])
    assert _read(picture, boxes) == (3, {(0, 1), (1, 2)})


def test_steps_that_nearly_touch_are_joined_by_a_stub():
    picture = np.full((420, 400, 3), 255, np.uint8)
    boxes = [(100, y, 200, 70) for y in (20, 104, 188, 272)]
    for box in boxes:
        _step(picture, box)
    for box in boxes[:-1]:
        cv2.line(picture, (200, box[1] + 70), (200, box[1] + 84), BLACK, 5)
    assert _read(picture, boxes) == (4, {(0, 1), (1, 2), (2, 3)})


def test_a_loop_may_end_at_a_word_beside_its_arrow():
    picture = np.full((560, 720, 3), 255, np.uint8)
    boxes = [*COLUMN, SIDE]
    for y in (90, 230, 370):
        _arrow(picture, [(290, y), (290, y + 80)])
    _arrow(picture, [(380, 340), (480, 340)])
    cv2.polylines(picture, [np.array([(560, 310), (560, 262), (290, 262)])], False, BLACK, 2)
    cv2.rectangle(picture, (296, 248), (346, 276), WHITE, -1)
    cv2.putText(picture, "Yes", (300, 270), 0, 0.7, BLACK, 2, cv2.LINE_AA)
    for i, box in enumerate(boxes):
        _step(picture, box, diamond=i == 1)
    assert _read(picture, boxes) == (5, CHAIN | {(4, 2)})


def test_small_steps_next_to_large_diamonds():
    picture = np.full((1300, 700, 3), 255, np.uint8)
    boxes = [(290, 20, 120, 40), (200, 140, 300, 300), (200, 540, 300, 300), (310, 940, 80, 40)]
    for i, box in enumerate(boxes):
        _step(picture, box, diamond=i in (1, 2))
        x, y, w, h = box
        cv2.putText(picture, "Allow", (x + w // 2 - 22, y + h // 2 + 6), 0, 0.5, BLACK, 1)
    for a, b in zip(boxes, boxes[1:], strict=False):
        _arrow(picture, [(350, a[1] + a[3]), (350, b[1])])
    assert _read(picture, boxes)[0] == 4


@pytest.mark.parametrize("fill", [WHITE, (30, 30, 30)], ids=["empty", "solid"])
def test_a_subroutine_has_thin_lines_at_its_sides(fill):
    picture = np.full((300, 700, 3), 255, np.uint8)
    boxes = [(40, 100, 180, 64), (260, 100, 180, 64), (480, 100, 180, 64)]
    for box in boxes:
        _step(picture, box, fill)
    x, y, w, h = boxes[1]
    line = BLACK if fill == WHITE else (225, 225, 225)
    for at in (x + 11, x + w - 11):
        cv2.line(picture, (at, y + 2), (at, y + h - 2), line, 1)
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    assert read_shapes(gray, boxes) == ["process", "subroutine", "process"]


def test_a_box_like_a_certain_step_holds_no_words():
    boxes = {i: (0.0, 100.0 * i, 120.0, 40.0) for i in range(4)}
    fills = {0: np.array([90, 200, 90]), 1: np.array([90, 90, 200])}
    fills |= {2: np.array([200, 200, 90]), 3: np.array([90, 90, 200])}
    # The head at the second box could not be read. The last one, of the same kind, is an end.
    joined = {(0, 1): (0.0, 0.1), (1, 2): (0.0, 1.0), (2, 3): (0.0, 1.0)}
    assert find_word_boxes(boxes, fills, joined, [(0, 1), (1, 2), (2, 3)], set()) == []


def test_two_arrows_back_and_forth_keep_their_own_lines():
    picture = np.full((420, 640, 3), 255, np.uint8)
    boxes = [(60, 280, 160, 80), (400, 150, 160, 70), (170, 20, 160, 60)]
    # From the first step up and right, where the arrow from the third one joins. And back below.
    cv2.polylines(picture, [np.array([(140, 280), (140, 185), (250, 185)])], False, BLACK, 3)
    _arrow(picture, [(250, 80), (250, 185), (400, 185)], thick=3)
    _arrow(picture, [(480, 220), (480, 320), (220, 320)], thick=3)
    for box in boxes:
        _step(picture, box)
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    nodes = [Node(i, box) for i, box in enumerate(boxes)]
    routes = trace_arrows(gray, nodes, [(0, 1), (1, 0), (2, 1)])
    there, back = (np.array(routes[edge]["path"]) for edge in ((0, 1), (1, 0)))
    assert there[:, 1].min() < 200
    assert there[:, 1].max() <= 285
    assert back[:, 1].max() > 310
