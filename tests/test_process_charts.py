# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"""Process charts with lanes, arrows drawn in two parts, and screenshots of drawing programs."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from diagram2code.vision.corners import join_corners
from diagram2code.vision.read_context import _skips
from diagram2code.vision.screens import find_buttons
from diagram2code.web import api

BLACK, WHITE = (40, 40, 40), (255, 255, 255)


@pytest.fixture(autouse=True)
def _no_reader(monkeypatch):
    monkeypatch.setattr(api, "_labels", lambda *_: {})


def _page(height: int, width: int) -> np.ndarray:
    return np.full((height, width, 3), 255, np.uint8)


def _step(picture, box, fill=WHITE, words="Check") -> None:
    x, y, w, h = box
    cv2.rectangle(picture, (x, y), (x + w, y + h), fill, -1)
    cv2.rectangle(picture, (x, y), (x + w, y + h), BLACK, 2)
    cv2.putText(picture, words, (x + w // 2 - 28, y + h // 2 + 6), 0, 0.6, BLACK, 1, cv2.LINE_AA)


def _circle(picture, box, thick=2) -> None:
    x, y, w, _ = box
    cv2.circle(picture, (x + w // 2, y + w // 2), w // 2, WHITE, -1, cv2.LINE_AA)
    cv2.circle(picture, (x + w // 2, y + w // 2), w // 2, BLACK, thick, cv2.LINE_AA)


def _arrow(picture, points) -> None:
    points = np.array(points)
    way = np.sign(points[-1] - points[-2])
    base, side = points[-1] - 12 * way, way[::-1]
    cv2.polylines(picture, [np.array([*points[:-1], base + way * 2])], False, BLACK, 2)
    cv2.fillPoly(picture, [np.array([points[-1], base + 6 * side, base - 6 * side])], BLACK)


def _read(picture: np.ndarray, boxes: list) -> tuple[int, set[tuple[int, int]]]:
    """How many steps were found, and the arrows by the numbers of their steps."""
    flow = api.detect(cv2.imencode(".png", picture)[1].tobytes())["flow"]

    def number(node) -> int:
        far = [np.abs(np.subtract(box, node["bbox"])).sum() for box in boxes]
        return int(np.argmin(far))

    names = {node["id"]: number(node) for node in flow["nodes"]}
    return len(names), {(names[e["from"]], names[e["to"]]) for e in flow["edges"]}


BOXES = [(60, 60, 140, 60), (320, 60, 140, 60), (320, 240, 140, 60), (580, 240, 140, 60)]
ARROWS = [
    [(200, 90), (319, 90)],
    [(390, 120), (390, 239)],
    [(460, 270), (579, 270)],
]
CHAIN = {(0, 1), (1, 2), (2, 3)}


@pytest.mark.parametrize("lanes", [((235, 215, 180), (190, 225, 190)), ((200, 200, 240),) * 2])
def test_lanes_with_a_colour_of_their_own(lanes):
    picture = _page(380, 800)
    for i, color in enumerate(lanes):
        cv2.rectangle(picture, (10, 10 + 180 * i), (790, 190 + 180 * i), color, -1)
        cv2.rectangle(picture, (10, 10 + 180 * i), (790, 190 + 180 * i), BLACK, 1)
    for points in ARROWS:
        _arrow(picture, points)
    for box in BOXES:
        _step(picture, box)
    assert _read(picture, BOXES) == (4, CHAIN)


def test_arrows_cross_lanes_that_are_as_dark_as_they_are():
    picture = _page(560, 860)
    boxes = [(60, 60, 140, 60), (320, 60, 140, 60), (320, 420, 140, 60), (620, 420, 140, 60)]
    for y in (10, 190, 370, 550):
        cv2.line(picture, (10, y), (850, y), BLACK, 2)
    for x in (10, 850):
        cv2.line(picture, (x, 10), (x, 550), BLACK, 2)
    _arrow(picture, [(200, 90), (319, 90)])
    _arrow(picture, [(390, 120), (390, 419)])
    _arrow(picture, [(460, 450), (619, 450)])
    _arrow(picture, [(690, 420), (690, 90), (461, 90)])
    for box in boxes:
        _step(picture, box)
    assert _read(picture, boxes) == (4, CHAIN | {(3, 1)})


def test_the_last_circle_does_not_lead_to_the_first():
    picture = _page(180, 760)
    boxes = [(40, 72, 36, 36), (180, 60, 140, 60), (420, 60, 140, 60), (660, 72, 36, 36)]
    for a, b in ((76, 179), (320, 419), (560, 659)):
        _arrow(picture, [(a, 90), (b, 90)])
    _circle(picture, boxes[0])
    _circle(picture, boxes[3], thick=4)
    for box in boxes[1:3]:
        _step(picture, box)
    assert _read(picture, boxes) == (4, CHAIN)


def test_a_small_circle_on_the_border_of_a_step():
    picture = _page(400, 800)
    boxes = [(60, 60, 140, 80), (320, 60, 140, 80), (580, 60, 140, 80), (580, 260, 140, 80)]
    boxes.append((372, 122, 36, 36))
    _arrow(picture, [(200, 100), (319, 100)])
    _arrow(picture, [(460, 100), (579, 100)])
    _arrow(picture, [(390, 158), (390, 300), (579, 300)])
    for box in boxes[:4]:
        _step(picture, box)
    _circle(picture, boxes[4])
    count, arrows = _read(picture, boxes)
    assert count == 5
    assert {(0, 1), (1, 2), (4, 3)} <= arrows


def _drawn(*lines) -> np.ndarray:
    ink = np.zeros((200, 300), np.uint8)
    for a, b in lines:
        cv2.line(ink, a, b, 1, 2)
    return ink > 0


def test_two_lines_that_almost_meet_are_one():
    ink = _drawn(((20, 100), (150, 100)), ((156, 105), (156, 180)))
    missing = join_corners(ink, [])
    assert missing.any()
    count, _ = cv2.connectedComponents((ink | missing).astype(np.uint8))
    assert count == 2  # the page and one line


@pytest.mark.parametrize(
    "lines",
    [
        [((20, 100), (140, 100)), ((160, 100), (280, 100)), ((150, 20), (150, 180))],
        [((20, 100), (150, 100)), ((172, 20), (172, 180))],
    ],
    ids=["passes behind", "too far"],
)
def test_lines_that_do_not_belong_together_stay_apart(lines):
    assert not join_corners(_drawn(*lines), []).any()


def test_a_line_that_ends_at_a_patch_with_words_is_left_alone():
    ink = _drawn(((150, 20), (150, 80)), ((150, 126), (150, 190)))
    ink[86:121, 110:190] = True
    assert not join_corners(ink, []).any()


def test_a_line_that_ends_at_a_step_is_left_alone():
    ink = _drawn(((20, 100), (150, 100)), ((156, 105), (156, 180)))
    assert not join_corners(ink, [(152, 60, 100, 60)]).any()


def _chart(picture, left: int, top: int, ink=BLACK) -> list:
    """Four steps in a column, joined by arrows."""
    boxes = [(left, top + 110 * i, 140, 56) for i in range(4)]
    for (x, y, w, h), (_, below, _, _) in zip(boxes, boxes[1:], strict=False):
        middle = x + w // 2
        cv2.line(picture, (middle, y + h), (middle, below - 10), ink, 2)
        wings = [(middle, below - 1), (middle - 6, below - 13), (middle + 6, below - 13)]
        cv2.fillPoly(picture, [np.array(wings)], ink)
    for x, y, w, h in boxes:
        cv2.rectangle(picture, (x, y), (x + w, y + h), ink, 2)
        cv2.putText(picture, "Check", (x + 42, y + 34), 0, 0.6, ink, 1, cv2.LINE_AA)
    return boxes


def test_buttons_around_a_chart_are_no_steps():
    picture = _page(700, 900)
    boxes = _chart(picture, 380, 130)
    for i in range(3):  # along the top, then along the left
        cv2.rectangle(picture, (560 + 110 * i, 14), (650 + 110 * i, 48), BLACK, 2)
        cv2.rectangle(picture, (16, 150 + 70 * i), (60, 194 + 70 * i), BLACK, 2)
    assert _read(picture, boxes) == (4, CHAIN)


def test_steps_that_no_arrow_leads_to_stay():
    boxes = {i: (380, 130 + 110 * i, 140, 56) for i in range(4)}
    chain = [(0, 1), (1, 2), (2, 3)]
    row = {4 + i: (60 + 200 * i, 600, 140, 56) for i in range(4)}
    assert find_buttons(boxes | row, chain, (680, 900)) == set()


def test_a_dark_chart_on_a_white_page():
    picture = _page(620, 700)
    picture[40:580, 60:640] = (32, 24, 28)
    boxes = _chart(picture, 280, 90, ink=(235, 235, 235))
    assert _read(picture, boxes) == (4, CHAIN)


def test_the_dots_of_a_grid_are_no_steps_left_out():
    boxes = {0: (100, 20, 120, 50), 1: (100, 150, 120, 50)}
    ink = np.zeros((240, 320), bool)
    for y in (90, 110, 130):
        ink[y - 2 : y + 2, 158:162] = True
    assert _skips(ink, boxes) == [(0, 1)]
    for y in range(90, 140, 20):
        for x in range(20, 310, 20):
            ink[y - 2 : y + 2, x - 2 : x + 2] = True
    assert _skips(ink, boxes) == []
