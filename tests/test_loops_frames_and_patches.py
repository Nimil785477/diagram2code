# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"""Loops that end on another arrow, frames around steps, words on pale patches, and fine dots."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from diagram2code.vision.find_bars import find_bars
from diagram2code.vision.frames import without_frames
from diagram2code.vision.patches import arrows_on_patches, find_patches, words_on_patches
from diagram2code.web import api

BLACK, FILL = (40, 40, 40), (255, 236, 236)
START, TEST, FIX = (100, 40, 180, 60), (100, 220, 180, 60), (380, 220, 160, 60)


@pytest.fixture(autouse=True)
def _no_reader(monkeypatch):
    monkeypatch.setattr(api, "_labels", lambda *_: {})


def _head(picture, tip, way, size=12) -> None:
    along, side = np.array(way), np.array(way)[::-1]
    base = np.array(tip) - size * along
    points = np.array([tip, base + size // 2 * side, base - size // 2 * side])
    cv2.fillPoly(picture, [points], BLACK, cv2.LINE_AA)


def _box(picture, box, fill=(255, 255, 255)) -> None:
    x, y, w, h = box
    cv2.rectangle(picture, (x, y), (x + w, y + h), fill, -1)
    cv2.rectangle(picture, (x, y), (x + w, y + h), BLACK, 2)


def _loop(thick: int = 2, head: int = 12) -> np.ndarray:
    """Three steps in a column. The second one leads to a fourth beside it, and that one back."""
    picture = np.full((580, 640, 3), 255, np.uint8)
    for a, b in (((190, 100), (190, 220)), ((190, 280), (190, 420)), ((280, 250), (380, 250))):
        cv2.line(picture, a, b, BLACK, thick)
    way = np.array([[460, 220], [460, 150], [190, 150]])
    cv2.polylines(picture, [way], False, BLACK, thick)
    for box in (START, TEST, FIX, (100, 420, 180, 60)):
        _box(picture, box)
    _head(picture, (190, 218), (0, 1), head)
    _head(picture, (190, 418), (0, 1), head)
    _head(picture, (378, 250), (1, 0), head)
    return picture


def _arrows(picture: np.ndarray) -> tuple[int, set[tuple[tuple[int, int], tuple[int, int]]]]:
    """How many steps, and every arrow as the middles of its steps, on a grid of 20 px."""
    flow = api.detect(cv2.imencode(".png", picture)[1].tobytes())["flow"]
    middles = {
        n["id"]: (n["bbox"][0] + n["bbox"][2] / 2, n["bbox"][1] + n["bbox"][3] / 2)
        for n in flow["nodes"]
    }
    grid = {i: (round(x / 20), round(y / 20)) for i, (x, y) in middles.items()}
    return len(middles), {(grid[e["from"]], grid[e["to"]]) for e in flow["edges"]}


def _grid(x: float, y: float) -> tuple[int, int]:
    return round(x / 20), round(y / 20)


LOOP = {
    (_grid(190, 70), _grid(190, 250)),
    (_grid(190, 250), _grid(190, 450)),
    (_grid(190, 250), _grid(460, 250)),
    (_grid(460, 250), _grid(190, 250)),
}


def test_a_loop_that_ends_on_another_arrow_leads_to_its_step():
    assert _arrows(_loop()) == (4, LOOP)


def test_the_same_in_a_chart_that_runs_to_the_left():
    picture = np.full((330, 780, 3), 255, np.uint8)
    for a, b in (((560, 90), (460, 90)), ((320, 90), (220, 90)), ((390, 120), (390, 220))):
        cv2.line(picture, a, b, BLACK, 2)
    way = np.array([[460, 250], [515, 250], [515, 90]])
    cv2.polylines(picture, [way], False, BLACK, 2)
    for box in ((560, 60, 140, 60), (320, 60, 140, 60), (80, 60, 140, 60), (320, 220, 140, 60)):
        _box(picture, box)
    for tip, along in (((462, 90), (-1, 0)), ((222, 90), (-1, 0)), ((390, 218), (0, 1))):
        _head(picture, tip, along, 8)
    first, second, last, fix = _grid(630, 90), _grid(390, 90), _grid(150, 90), _grid(390, 250)
    assert _arrows(picture) == (
        4,
        {(first, second), (second, last), (second, fix), (fix, second)},
    )


def test_a_thick_loop_is_no_bar():
    picture = cv2.cvtColor(_loop(8, 22), cv2.COLOR_BGR2GRAY)
    boxes = [(100, 40, 180, 60), (100, 220, 180, 60), (380, 220, 160, 60), (100, 420, 180, 60)]
    assert find_bars(picture, boxes, 60.0) == []


def _with_patch() -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Two steps with an arrow that runs under half transparent words, as Mermaid draws it."""
    picture = np.full((200, 700, 3), 255, np.uint8)
    cv2.line(picture, (180, 100), (500, 100), BLACK, 2)
    patch = picture[85:115, 270:400]
    patch[:] = (0.5 * patch + 0.5 * 236).astype(np.uint8)
    cv2.putText(picture, "Generates", (274, 107), 0, 0.75, BLACK, 2, cv2.LINE_AA)
    for box in ((20, 60, 160, 80), (510, 60, 160, 80)):
        _box(picture, box, FILL)
    _head(picture, (508, 100), (1, 0))
    return picture, (270, 85, 130, 30)


def test_words_on_a_pale_patch_are_told_from_the_arrow_below():
    picture, patch = _with_patch()
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    steps = [(20, 60, 160, 80), (510, 60, 160, 80)]
    found = find_patches(gray, steps)
    assert len(found) == 1
    assert np.abs(np.subtract(found[0], patch)).max() <= 3

    drawn = arrows_on_patches(gray, gray, found)
    assert (drawn[97:104, 270:400].min(axis=0) < 120).all()  # the arrow goes on
    assert (drawn[86:94, 275:395] > 230).all()  # and the words are gone
    words = words_on_patches(gray, gray, found)
    assert (words[86:114, 396:399] == 255).all()  # no arrow beside the last letter
    assert words[86:114, 275:390].min() < 60

    assert _arrows(picture) == (2, {(_grid(100, 100), _grid(590, 100))})


def test_letters_are_no_patches():
    picture = np.full((200, 500), 255, np.uint8)
    cv2.rectangle(picture, (40, 40), (440, 160), 40, 2)
    cv2.putText(picture, "NApbdoeg", (60, 115), cv2.FONT_HERSHEY_DUPLEX, 1.6, 40, 2, cv2.LINE_AA)
    assert find_patches(picture, [(40, 40, 400, 120)], anywhere=True) == []


def _framed(dotted: bool = False) -> np.ndarray:
    """An arrow from a step in one frame to a step in another one."""
    picture = np.full((330, 900, 3), 255, np.uint8)
    for x, w in ((20, 300), (520, 340)):
        cv2.rectangle(picture, (x, 20), (x + w, 300), (222, 255, 255), -1)
        cv2.rectangle(picture, (x, 20), (x + w, 300), (51, 170, 170), 1)
        cv2.putText(picture, "Group", (x + 90, 48), 0, 0.7, BLACK, 1, cv2.LINE_AA)
    if dotted:
        for x in range(232, 588, 6):
            picture[159:162, x : x + 3] = BLACK
    else:
        cv2.line(picture, (230, 160), (590, 160), BLACK, 2)
    for box in ((80, 120, 150, 80), (600, 120, 160, 80)):
        _box(picture, box, FILL)
    _head(picture, (598, 160), (1, 0))
    return picture


@pytest.mark.parametrize("dotted", [False, True])
def test_frames_are_neither_steps_nor_arrows(dotted):
    assert _arrows(_framed(dotted)) == (2, {(_grid(155, 160), _grid(680, 160))})


def test_only_frames_with_steps_are_taken_out():
    gray = cv2.cvtColor(_framed(), cv2.COLOR_BGR2GRAY)
    steps = [(80, 120, 150, 80), (600, 120, 160, 80)]
    clean = without_frames(gray, gray, steps)
    assert (clean[15:26, 60:80] == 255).all()
    assert (clean[158:162, 316:326].min(axis=0) < 90).all()  # the arrow that crosses the border
    np.testing.assert_array_equal(clean[125:195, 90:220], gray[125:195, 90:220])

    plain = cv2.cvtColor(_loop(), cv2.COLOR_BGR2GRAY)
    assert without_frames(plain, plain, [START, TEST, FIX]) is plain
