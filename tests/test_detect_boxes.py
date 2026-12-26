from __future__ import annotations

import cv2
import numpy as np
import pytest

from diagram2code.vision.detect_shapes import detect_rectangles
from diagram2code.vision.preprocess import preprocess_bgr_to_bin

LEFT = (40, 60, 100, 60)
RIGHT = (260, 60, 100, 60)


def _canvas() -> np.ndarray:
    return np.full((220, 420, 3), 255, np.uint8)


def _rect(img: np.ndarray, box: tuple[int, int, int, int]) -> None:
    x, y, w, h = box
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), 2)


def _boxes(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    _, binary = preprocess_bgr_to_bin(img)
    return [node.bbox for node in detect_rectangles(binary)]


def _close(found: list[tuple[int, ...]], expected: list[tuple[int, ...]], tol: int = 5) -> bool:
    return len(found) == len(expected) and all(
        max(abs(a - b) for a, b in zip(f, e, strict=True)) <= tol
        for f, e in zip(found, expected, strict=True)
    )


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ((140, 90), (260, 90)),  # touches both borders
        ((90, 90), (310, 90)),  # runs from centre to centre
        ((90, 90), (310, 75)),  # crosses the borders at an angle
    ],
)
def test_boxes_are_found_when_an_arrow_touches_them(start, end) -> None:
    img = _canvas()
    cv2.arrowedLine(img, start, end, (0, 0, 0), 2, tipLength=0.08)
    _rect(img, LEFT)
    _rect(img, RIGHT)
    assert _close(_boxes(img), [LEFT, RIGHT])


def test_boxes_are_found_on_a_dark_background() -> None:
    img = _canvas()
    cv2.line(img, (140, 90), (260, 90), (0, 0, 0), 2)
    _rect(img, LEFT)
    _rect(img, RIGHT)
    assert _close(_boxes(255 - img), [LEFT, RIGHT])


def test_diamond_and_oval_are_found_when_arrows_touch_them() -> None:
    img = _canvas()
    diamond = np.array([(90, 60), (140, 90), (90, 120), (40, 90)], np.int32)
    cv2.polylines(img, [diamond], True, (0, 0, 0), 2)
    cv2.ellipse(img, (310, 90), (50, 30), 0, 0, 360, (0, 0, 0), 2)
    cv2.line(img, (140, 90), (260, 90), (0, 0, 0), 2)
    assert _close(_boxes(img), [LEFT, RIGHT])


def test_loop_of_connectors_is_not_a_box() -> None:
    img = _canvas()
    _rect(img, LEFT)
    _rect(img, RIGHT)
    cv2.line(img, (140, 90), (260, 90), (0, 0, 0), 2)
    cv2.polylines(
        img, [np.array([(90, 120), (90, 180), (310, 180), (310, 120)])], False, (0, 0, 0), 2
    )
    assert _close(_boxes(img), [LEFT, RIGHT])


def test_light_text_on_a_coloured_box_is_not_a_node() -> None:
    img = _canvas()
    for x, y, w, h in (LEFT, RIGHT):
        cv2.rectangle(img, (x, y), (x + w, y + h), (180, 90, 30), -1)
        cv2.putText(img, "Load", (x + 26, y + 36), 0, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    assert _close(_boxes(img), [LEFT, RIGHT], tol=9)  # the fill thickens the border
