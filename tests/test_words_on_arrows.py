# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"""Charts as Mermaid draws them: words on arrows in boxes of their own, dark boxes, large text."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from diagram2code.schema import Node
from diagram2code.vision.preprocess import page_color, to_gray
from diagram2code.vision.word_boxes import Words, find_word_boxes
from diagram2code.web import api

WHITE, INK = (255, 255, 255), (51, 51, 51)
LILAC, VIOLET, GREY = (255, 236, 236), (219, 112, 147), (232, 232, 232)


def _box(picture, x, y, w, h, fill, rim) -> None:
    cv2.rectangle(picture, (x, y), (x + w, y + h), fill, -1)
    if rim is not None:
        cv2.rectangle(picture, (x, y), (x + w, y + h), rim, 2)


def _write(picture, x, y, words, color=INK) -> None:
    cv2.putText(picture, words, (x, y), 0, 0.8, color, 2, cv2.LINE_AA)


def _down(picture, x, top, bottom, head=True) -> None:
    cv2.line(picture, (x, top), (x, bottom - (10 if head else 0)), INK, 2)
    if head:
        tip = np.array([[x, bottom], [x - 7, bottom - 13], [x + 7, bottom - 13]])
        cv2.fillPoly(picture, [tip], INK, cv2.LINE_AA)


def _chart(words_fill, words_rim) -> np.ndarray:
    """Three steps below each other, with words in a box on both arrows."""
    picture = np.full((620, 360, 3), WHITE, np.uint8)
    for y in (30, 260, 490):
        _box(picture, 70, y, 220, 90, LILAC, VIOLET)
        _write(picture, 138, y + 54, "Lorem")
    for y in (120, 350):
        _down(picture, 180, y, y + 45, head=False)
        _down(picture, 180, y + 83, y + 138)
        _box(picture, 130, y + 45, 100, 38, words_fill, words_rim)
        cv2.putText(picture, "one", (156, y + 70), 0, 0.7, INK, 2, cv2.LINE_AA)
    return picture


def _read(picture: np.ndarray) -> dict:
    return api.detect(cv2.imencode(".png", picture)[1].tobytes())["flow"]


@pytest.mark.parametrize(
    ("fill", "rim"), [(GREY, None), (WHITE, INK)], ids=["patch", "with an outline"]
)
def test_words_in_a_box_belong_to_the_arrow(fill, rim) -> None:
    flow = _read(_chart(fill, rim))
    order = [n["id"] for n in sorted(flow["nodes"], key=lambda n: n["bbox"][1])]
    assert len(order) == 3
    assert {(e["from"], e["to"]) for e in flow["edges"]} == {
        (order[0], order[1]),
        (order[1], order[2]),
    }
    assert len(flow["edges"]) == 2
    assert all(120 <= e["at"][0] <= 240 for e in flow["edges"] if "at" in e)


def test_a_step_of_another_colour_stays_a_step() -> None:
    picture = _chart(GREY, None)
    picture[:] = WHITE
    for y, fill in ((30, LILAC), (260, (180, 220, 255)), (490, LILAC)):
        _box(picture, 70, y, 220, 90, fill, VIOLET)
        _write(picture, 138, y + 54, "Lorem")
    _down(picture, 180, 120, 258)
    _down(picture, 180, 350, 488)
    flow = _read(picture)
    assert (len(flow["nodes"]), len(flow["edges"])) == (3, 2)


def test_black_boxes_that_cover_most_of_the_picture_are_not_the_page() -> None:
    picture = np.full((154, 930, 3), WHITE, np.uint8)
    for x, fill, rim in ((13, (0, 0, 0), None), (359, LILAC, VIOLET), (692, (0, 0, 0), None)):
        _box(picture, x, 13, 230, 127, fill, rim)
        _write(picture, x + 75, 86, "Lorem", INK if rim else WHITE)
    for left, right in ((243, 357), (589, 690)):
        cv2.line(picture, (left, 77), (right - 10, 77), INK, 2)
        cv2.fillPoly(picture, [np.array([[right, 77], [right - 15, 70], [right - 15, 84]])], INK)
    assert page_color(picture).tolist() == [255, 255, 255]
    assert to_gray(picture)[3, 3] > 200
    flow = _read(picture)
    steps = sorted(flow["nodes"], key=lambda n: n["bbox"][0])
    assert [n.get("shape", "process") for n in steps] == ["process"] * 3
    assert [n.get("fill") for n in steps] == ["#000000", "#ececff", "#000000"]
    assert flow.get("look", {}).get("page") is None
    ids = [n["id"] for n in steps]
    assert {(e["from"], e["to"]) for e in flow["edges"]} == {(ids[0], ids[1]), (ids[1], ids[2])}


def test_a_border_around_a_picture_is_not_the_page() -> None:
    picture = np.full((200, 300, 3), WHITE, np.uint8)
    cv2.rectangle(picture, (0, 0), (299, 199), (0, 0, 0), 1)
    assert page_color(picture).tolist() == [255, 255, 255]


def test_a_step_passed_without_arrowheads_stays_if_it_looks_like_the_others() -> None:
    fills = {i: np.array([255, 236, 236]) for i in range(4)}
    boxes = {i: (0.0, 100.0 * i, 80.0, 40.0) for i in range(4)}
    joined = {(0, 1): (0.0, 0.1), (1, 2): (0.0, 0.05), (2, 3): (0.0, 1.0)}
    assert find_word_boxes(boxes, fills, joined, [(0, 1), (1, 2), (2, 3)], set()) == []
    fills[1] = np.array([255, 255, 255])
    fills[2] = np.array([255, 236, 236])
    assert find_word_boxes(boxes, fills, joined, [(0, 1), (1, 2), (2, 3)], set()) == [
        Words(1, 0, 2)
    ]


def test_two_words_in_a_row_are_one_arrow() -> None:
    nodes = [Node(i, (0, 100 * i, 80, 40)) for i in range(4)]
    words = [Words(1, 0, 2), Words(2, 1, 3)]
    routes: dict = {}
    kept, edges = api._join_words(
        words, nodes, [(0, 1), (1, 2), (2, 3)], {1: "one", 2: ""}, {}, routes, {}
    )
    assert [node.id for node in kept] == [0, 3]
    assert edges == [(0, 3)]


def test_a_first_step_with_two_arrows_out_is_not_words() -> None:
    boxes = {i: (0.0, 100.0 * i, 80.0, 40.0) for i in range(4)}
    fills = {i: np.array([255, 236, 236]) for i in range(4)} | {0: np.array([180, 220, 255])}
    joined = {(0, 1): (0.0, 1.0), (0, 2): (0.0, 0.9), (2, 3): (0.0, 1.0)}
    edges = [(0, 1), (0, 2), (2, 3)]
    assert find_word_boxes(boxes, fills, joined, edges, set()) == []
    boxes[0] = (0.0, 0.0, 40.0, 20.0)  # low, as words are on an arrow with two heads
    assert find_word_boxes(boxes, fills, joined, edges, set()) == [Words(0, 2, 1, True)]


def test_a_chart_with_a_colour_for_every_kind_of_step_keeps_all_steps() -> None:
    boxes = {i: (0.0, 100.0 * i, 80.0, 40.0) for i in range(4)}
    fills = {
        i: np.array(c) for i, c in enumerate([(9, 9, 200), (9, 200, 9), (200, 9, 9), (0, 0, 0)])
    }
    edges = [(0, 1), (1, 2), (2, 3)]
    # Without arrowheads, one mark that looks a little like one proves nothing.
    joined = {(0, 1): (0.0, 0.0), (1, 2): (0.0, 0.0), (2, 3): (0.0, 0.0), (0, 3): (0.0, 0.7)}
    assert find_word_boxes(boxes, fills, joined, edges, set()) == []
    # A line with more than two ends also arrives at step 1, and is not in `joined`.
    joined = {(0, 1): (0.0, 0.1), (1, 2): (0.0, 1.0), (2, 3): (0.0, 1.0)}
    assert find_word_boxes(boxes, fills, joined, [*edges, (3, 1)], set()) == []
    assert find_word_boxes(boxes, fills, joined, edges, set()) == [Words(1, 0, 2)]
