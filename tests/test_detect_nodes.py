from __future__ import annotations

import cv2
import numpy as np

from diagram2code.vision.detect_nodes import detect_nodes

BOXES = [(40, 40, 130, 60), (40, 260, 130, 60), (420, 40, 130, 60), (420, 260, 130, 60)]


def _canvas() -> np.ndarray:
    img = np.full((380, 600), 255, np.uint8)
    for i, (x, y, w, h) in enumerate(BOXES):
        cv2.rectangle(img, (x, y), (x + w, y + h), 0, 2)
        cv2.putText(img, f"Step {i}", (x + 30, y + 38), 0, 0.7, 0, 1, cv2.LINE_AA)
    return img


def _same(found, expected, tol: int = 6) -> bool:
    found = sorted(node.bbox for node in found)
    return len(found) == len(expected) and all(
        max(abs(p - q) for p, q in zip(a, b, strict=True)) <= tol
        for a, b in zip(found, sorted(expected), strict=True)
    )


def _cross(img: np.ndarray) -> None:
    for start, end in (((170, 70), (420, 290)), ((170, 290), (420, 70)), ((170, 60), (420, 60))):
        cv2.line(img, start, end, 0, 2, cv2.LINE_AA)
    cv2.line(img, (170, 300), (420, 300), 0, 2, cv2.LINE_AA)


def test_gaps_between_crossing_arrows_are_not_nodes() -> None:
    img = _canvas()
    _cross(img)
    assert _same(detect_nodes(img), BOXES)


def test_nodes_are_found_in_small_and_large_pictures() -> None:
    img = _canvas()
    _cross(img)
    for scale in (0.6, 3.0):
        smooth = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        found = detect_nodes(cv2.resize(img, None, fx=scale, fy=scale, interpolation=smooth))
        expected = [tuple(round(v * scale) for v in box) for box in BOXES]
        assert _same(found, expected, tol=round(6 * max(scale, 1)))


def test_cylinder_and_start_dot_are_nodes() -> None:
    img = _canvas()
    x, y, w, h = 235, 130, 110, 90
    cv2.ellipse(img, (x + w // 2, y + 12), (w // 2, 12), 0, 0, 360, 0, 2, cv2.LINE_AA)
    cv2.line(img, (x, y + 12), (x, y + h - 12), 0, 2)
    cv2.line(img, (x + w, y + 12), (x + w, y + h - 12), 0, 2)
    cv2.ellipse(img, (x + w // 2, y + h - 12), (w // 2, 12), 0, 0, 180, 0, 2, cv2.LINE_AA)
    cv2.putText(img, "Data", (x + 28, y + 58), 0, 0.7, 0, 1, cv2.LINE_AA)
    cv2.circle(img, (290, 40), 14, 0, -1, cv2.LINE_AA)
    assert _same(detect_nodes(img), [*BOXES, (x, y, w, h), (276, 26, 28, 28)])


def test_squared_paper_is_not_full_of_nodes() -> None:
    img = np.full((380, 600), 252, np.uint8)
    img[::25, :] = 225
    img[:, ::25] = 225
    drawn = _canvas()
    for x, y, w, h in BOXES:
        img[y : y + h, x : x + w] = 252
    assert _same(detect_nodes(np.minimum(img, drawn)), BOXES)


def test_an_empty_picture_has_no_nodes() -> None:
    assert detect_nodes(np.full((200, 300), 255, np.uint8)) == []
