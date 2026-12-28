# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"""Charts whose boxes are told from the page by a pale colour, as in the usual look of Mermaid."""

from __future__ import annotations

import shutil

import cv2
import numpy as np
import pytest

from diagram2code.schema import Node
from diagram2code.vision.dashes import find_chains
from diagram2code.vision.detect_edges import detect_edges
from diagram2code.vision.detect_nodes import detect_nodes
from diagram2code.vision.extract_labels import extract_node_labels
from diagram2code.vision.preprocess import fine_ink, to_gray
from diagram2code.web import api

FILL, RIM, INK = (255, 236, 236), (219, 170, 190), (51, 51, 51)
BOXES = {
    "sow seeds": (30, 40, 120, 34),
    "water": (290, 40, 80, 34),
    "wait a week": (270, 170, 126, 34),
    "harvest": (40, 170, 96, 34),
}
WHITE, GREY, BLUE = (255, 255, 255), (192, 192, 192), (219, 40, 36)


def _curve(a: tuple, b: tuple, c: tuple, d: tuple) -> np.ndarray:
    t = np.linspace(0, 1, 400)[:, None]
    ends = [np.array(p, float) for p in (a, b, c, d)]
    return (
        (1 - t) ** 3 * ends[0]
        + 3 * t * (1 - t) ** 2 * ends[1]
        + 3 * t**2 * (1 - t) * ends[2]
        + t**3 * ends[3]
    )


def _arrow(picture: np.ndarray, line: np.ndarray, *, thick: int = 2, dotted: bool = False) -> None:
    tip, ahead = line[-1], line[-1] - line[-20]
    ahead = ahead / np.hypot(*ahead)
    side = np.array([-ahead[1], ahead[0]])
    line = line[np.hypot(*(line - tip).T) > 8]
    if dotted:
        way = np.r_[0, np.hypot(*np.diff(line, axis=0).T).cumsum()]
        for at in np.arange(0, way[-1], 5.0):
            middle = [np.interp(at, way, line[:, k]) for k in (0, 1)]
            cv2.circle(picture, [round(v * 16) for v in middle], 18, INK, -1, cv2.LINE_AA, 4)
    else:
        cv2.polylines(picture, [np.rint(line * 16).astype(int)], False, INK, thick, cv2.LINE_AA, 4)
    head = np.array([tip, tip - 12 * ahead + 6 * side, tip - 12 * ahead - 6 * side])
    cv2.fillPoly(picture, [np.rint(head * 16).astype(int)], INK, cv2.LINE_AA, 4)


def _chart(page: tuple) -> np.ndarray:
    picture = np.full((250, 430, 3), page, np.uint8)
    for text, (x, y, w, h) in BOXES.items():
        cv2.rectangle(picture, (x, y), (x + w, y + h), FILL, -1)
        cv2.rectangle(picture, (x, y), (x + w, y + h), RIM, 1)
        cv2.putText(picture, text, (x + 12, y + 22), 0, 0.5, INK, 1, cv2.LINE_AA)
    _arrow(picture, _curve((150, 57), (200, 57), (240, 57), (288, 57)), thick=4)
    _arrow(picture, _curve((330, 75), (330, 110), (333, 130), (333, 168)), dotted=True)
    _arrow(picture, _curve((270, 192), (220, 205), (180, 205), (138, 192)))
    _arrow(picture, _curve((88, 170), (88, 130), (88, 110), (88, 76)), thick=4)
    saved = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
    return cv2.imdecode(saved, cv2.IMREAD_COLOR)


@pytest.mark.parametrize("page", [WHITE, GREY, BLUE], ids=["white", "grey", "blue"])
def test_pale_boxes_and_all_three_kinds_of_arrow_are_read(page: tuple) -> None:
    gray = to_gray(_chart(page))
    nodes = detect_nodes(gray)
    names = {}
    for node in nodes:
        x, y, w, h = node.bbox
        for text, (left, top, wide, high) in BOXES.items():
            if left < x + w / 2 < left + wide and top < y + h / 2 < top + high:
                names[node.id] = text
    assert len(nodes) == 4
    assert sorted(names.values()) == sorted(BOXES)
    arrows = {(names[a], names[b]) for a, b in detect_edges(gray, nodes)}
    assert arrows == {
        ("sow seeds", "water"),
        ("water", "wait a week"),
        ("wait a week", "harvest"),
        ("harvest", "sow seeds"),
    }


def test_squared_paper_is_left_as_it_is() -> None:
    picture = np.full((400, 600, 3), (250, 253, 254), np.uint8)
    picture[::25] = picture[:, ::25] = (240, 225, 215)
    cv2.rectangle(picture, (100, 100), (260, 170), INK, 2)
    cv2.rectangle(picture, (360, 100), (500, 170), INK, 2)
    assert np.abs(to_gray(picture)[1:25, 1:25].astype(int) - 253).max() <= 2


def test_dots_that_cross_stay_on_their_own_curves() -> None:
    picture = np.full((300, 500, 3), 255, np.uint8)
    lines = [
        _curve((20, 40), (200, 40), (300, 250), (480, 250)),
        _curve((20, 250), (200, 250), (300, 40), (480, 40)),
    ]
    for line in lines:
        _arrow(picture, line, dotted=True)
    large = cv2.resize(picture, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    ink = fine_ink(cv2.cvtColor(large, cv2.COLOR_BGR2GRAY))
    chains = [chain.points / 2 for chain in find_chains(ink)]
    long = [points for points in chains if np.ptp(points[:, 0]) > 380]
    assert len(long) == 2
    for points in long:
        first, last = sorted((points[0], points[-1]), key=lambda end: end[0])
        assert (first[1] < 145) != (last[1] < 145)


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is not installed")
def test_a_single_letter_is_read_and_kept() -> None:
    pytest.importorskip("pytesseract")
    picture = np.full((60, 300, 3), 255, np.uint8)
    nodes = []
    for i, letter in enumerate("ABJK"):
        x = 10 + 72 * i
        cv2.rectangle(picture, (x, 10), (x + 44, 48), INK, 1)
        cv2.putText(picture, letter, (x + 14, 37), 0, 0.7, INK, 1, cv2.LINE_AA)
        nodes.append(Node(i, (x, 10, 44, 38)))
    assert extract_node_labels(picture, nodes) == dict(enumerate("ABJK"))
    named = [
        node["label"]
        for node in api.detect(cv2.imencode(".png", picture)[1].tobytes())["flow"]["nodes"]
    ]
    assert sorted(named) == list("ABJK")
