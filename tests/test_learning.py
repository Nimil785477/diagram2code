# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"""Learning from what a person corrects, on their own device, and turning an arrow round."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from diagram2code.vision.learn_shapes import MOST, look_at, recall
from diagram2code.vision.shape_model import read_shapes
from diagram2code.web import api

STATIC = Path(api.__file__).parent / "static"
BOXES = [(60, 40, 170, 90), (60, 200, 170, 90), (300, 40, 170, 80), (300, 200, 120, 120)]


def _page(thick: int = 2) -> np.ndarray:
    """Two diamonds, a box and a circle."""
    page = np.full((360, 520), 255, np.uint8)
    for x, y, w, h in BOXES[:2]:
        tips = [(x + w // 2, y), (x + w, y + h // 2), (x + w // 2, y + h), (x, y + h // 2)]
        cv2.polylines(page, [np.array(tips)], True, 0, thick, cv2.LINE_AA)
    x, y, w, h = BOXES[2]
    cv2.rectangle(page, (x, y), (x + w, y + h), 0, thick)
    x, y, w, h = BOXES[3]
    cv2.circle(page, (x + w // 2, y + h // 2), w // 2, 0, thick, cv2.LINE_AA)
    return page


def _symbols(page: np.ndarray) -> dict[str, dict]:
    found = look_at(page, BOXES, read_shapes(page, BOXES))
    return {str(i): symbol._asdict() for i, symbol in enumerate(found) if symbol}


def test_a_symbol_that_looks_like_a_corrected_one_gets_its_name() -> None:
    first, second = _symbols(_page()), _symbols(_page(thick=3))
    assert first["0"]["was"] == "decision"
    lesson = {**first["0"], "shape": "preparation"}
    assert recall(first, [lesson]) == {"0": "preparation", "1": "preparation"}
    assert recall(second, [lesson]) == {"0": "preparation", "1": "preparation"}


def test_without_lessons_nothing_changes() -> None:
    assert recall(_symbols(_page()), []) == {}


def test_of_two_lessons_that_fit_the_newer_one_counts() -> None:
    symbols = _symbols(_page())
    wrong = {**symbols["0"], "shape": "preparation"}
    right = {**symbols["0"], "shape": "decision"}
    assert recall(symbols, [wrong, right])["1"] == "decision"
    assert recall(symbols, [right, wrong])["1"] == "preparation"


def test_only_symbols_that_were_read_the_same_are_compared() -> None:
    symbols = _symbols(_page())
    lesson = {**symbols["0"], "was": "circle", "shape": "sum"}
    assert "0" not in recall(symbols, [lesson])


def test_nothing_is_learned_from_a_plain_box() -> None:
    """Someone may call it a decision. All other boxes stay boxes."""
    page = _page()
    assert read_shapes(page, BOXES)[2] == "process"
    assert "2" not in _symbols(page)


@pytest.mark.parametrize(
    "lessons",
    [
        None,
        "text",
        [None, 5, "x", []],
        [{"seen": "%%%", "was": "decision", "shape": "sum"}],
        [{"seen": "AAAA", "was": "decision", "shape": "sum"}],
        [{"seen": 7, "was": "decision", "shape": "sum"}],
        [{"was": "decision", "shape": ["sum"]}],
    ],
)
def test_a_broken_storage_does_no_harm(lessons) -> None:
    assert recall(_symbols(_page()), lessons) == {}


def test_only_the_newest_lessons_and_known_shapes_count() -> None:
    symbols = _symbols(_page())
    lesson = {**symbols["0"], "shape": "preparation"}
    other = {**symbols["3"], "shape": "sum"}
    assert "0" not in recall(symbols, [lesson, *[other] * MOST])
    assert api.recall(symbols, [{**lesson, "shape": "<b>"}]) == {"shapes": {}}


def test_a_reading_says_what_can_be_taught() -> None:
    picture = (STATIC / "example-orders.png").read_bytes()
    found = api.detect(picture)
    steps = {node["id"]: node["shape"] for node in found["flow"]["nodes"]}
    assert found["seen"]
    assert set(found["seen"]) <= set(steps)
    for step, symbol in found["seen"].items():
        assert symbol["was"] == steps[step]
        assert len(symbol["seen"]) < 1600  # 300 of them have to fit into a browser


def _flow() -> dict:
    nodes = [
        {"id": name.lower(), "label": name, "bbox": [60, 20 + 100 * i, 140, 50]}
        for i, name in enumerate(("First", "Second", "Third"))
    ]
    path = [[130, 70], [150, 95], [130, 120]]
    edges = [
        {"from": "first", "to": "second", "label": "go", "kind": "elbow", "path": path},
        {"from": "second", "to": "third", "label": ""},
    ]
    return {"nodes": nodes, "edges": edges}


@pytest.mark.parametrize("language", ["python", "javascript", "mermaid"])
def test_an_arrow_can_be_turned_round(language: str) -> None:
    written = api.write(_flow(), language)
    turned = api.turn(written["code"], language, ["first", "second"], written["flow"])
    edges = {(e["from"], e["to"]): e for e in turned["flow"]["edges"]}
    assert set(edges) == {("second", "first"), ("second", "third")}
    back = edges["second", "first"]
    assert back["label"] == "go"
    assert back["path"] == [[130, 120], [150, 95], [130, 70]]
    again = api.turn(turned["code"], language, ["second", "first"], turned["flow"])
    assert {(e["from"], e["to"]) for e in again["flow"]["edges"]} == {
        ("first", "second"),
        ("second", "third"),
    }


def test_code_of_your_own_is_not_lost_when_an_arrow_is_turned() -> None:
    written = api.write(_flow(), "python")
    own = written["code"].replace('"""First"""', '"""First"""\n    ctx["n"] = 1')
    assert own != written["code"]
    with pytest.raises(api.RequestError, match="code of your own"):
        api.turn(own, "python", ["first", "second"], written["flow"])


def test_two_arrows_never_become_one() -> None:
    flow = _flow()
    flow["edges"].append({"from": "second", "to": "first", "label": ""})
    written = api.write(flow, "mermaid")
    with pytest.raises(api.RequestError, match="arrow back"):
        api.turn(written["code"], "mermaid", ["first", "second"], written["flow"])


def test_what_is_learned_stays_in_the_browser() -> None:
    script = (STATIC / "learn.js").read_text(encoding="utf-8")
    assert not re.search(r"\bfetch\(|\bsend\(|collector|innerHTML", script)
    feedback = (STATIC / "feedback.js").read_text(encoding="utf-8")
    assert "taught" not in feedback  # neither with feedback, nor with what people share


def test_a_new_picture_stops_the_question_about_the_one_before() -> None:
    script = (STATIC / "feedback.js").read_text(encoding="utf-8")
    for name in ("async begin(", "beginText()"):
        start = script.index(name + ("picture" if "(" == name[-1] else " {"))
        assert "clearTimeout(lessons.waiting)" in script[start : start + 160]
