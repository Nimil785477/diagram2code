"""A real chart that used to be read wrongly: hollow arrowheads, diamonds, grey lines."""

from __future__ import annotations

import shutil

import cv2
import numpy as np
import pytest

from diagram2code.vision.detect_edges import detect_edges
from diagram2code.vision.detect_nodes import detect_nodes
from diagram2code.web import api

STEPS = {
    "Lamp fails": (12, 9, 226, 66),
    "Plugged in?": (7, 143, 236, 156),
    "Plug in lamp": (311, 189, 168, 66),
    "Bulb dead?": (7, 369, 236, 156),
    "Replace bulb": (315, 415, 168, 66),
    "Repair lamp": (41, 597, 168, 66),
}
ARROWS = [  # start of the line, tip, label and its place
    ((125, 75), (125, 141), None, None),
    ((243, 221), (311, 221), "No", (246, 200)),
    ((125, 299), (125, 367), "Yes", (142, 330)),
    ((243, 447), (315, 447), "Yes", (240, 426)),
    ((125, 525), (125, 595), "No", (142, 556)),
]
EXPECTED = {
    ("Lamp fails", "Plugged in?", ""),
    ("Plugged in?", "Plug in lamp", "No"),
    ("Plugged in?", "Bulb dead?", "Yes"),
    ("Bulb dead?", "Replace bulb", "Yes"),
    ("Bulb dead?", "Repair lamp", "No"),
}


def _chart(width: int, shade: int) -> np.ndarray:
    k = 3  # drawn large, then reduced, for smooth lines
    img = np.full((690 * k, 500 * k, 3), 255, np.uint8)
    line = (shade, shade, shade)

    def at(*points):
        return np.array(points, dtype=float) * k

    def outline(points, fill=None):
        corners = np.rint(at(*points)).astype(np.int32)
        if fill:
            cv2.fillPoly(img, [corners], fill)
        cv2.polylines(img, [corners], True, line, 2 * k, cv2.LINE_AA)

    def write(text, x, y, size=0.7):
        place = (int(x * k), int(y * k))
        cv2.putText(img, text, place, cv2.FONT_HERSHEY_SIMPLEX, size * k, (0, 0, 0), k + 2, 16)

    for start, tip, label, place in ARROWS:
        along = np.array(tip, float) - start
        along /= np.hypot(*along)
        side = np.array([-along[1], along[0]])
        neck = np.array(tip) - 26 * along
        ends = [tuple(int(v) for v in np.rint(p)) for p in at(start, neck)]
        cv2.line(img, *ends, line, 2 * k, cv2.LINE_AA)
        outline([tip, neck + 14 * side, neck - 14 * side], (255, 255, 255))
        if label:
            write(label, *place, size=0.75)
    for text, (x, y, w, h) in STEPS.items():
        if text.endswith("?"):
            points = [(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2)]
            outline(points, (204, 255, 255))
        else:
            outline([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], (217, 247, 217))
        write(text, x + w / 2 - 5.6 * len(text), y + h / 2 + 7, size=0.62)
    size = (width, round(width * 690 / 500))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _nearest(x: float, y: float) -> str:
    return min(
        STEPS,
        key=lambda s: (
            abs(STEPS[s][0] + STEPS[s][2] / 2 - x) + abs(STEPS[s][1] + STEPS[s][3] / 2 - y)
        ),
    )


@pytest.mark.parametrize("shade", [0, 150])
@pytest.mark.parametrize("width", [500, 900, 1400])
def test_steps_and_hollow_arrows_are_found_at_any_size(width: int, shade: int) -> None:
    gray = cv2.cvtColor(_chart(width, shade), cv2.COLOR_BGR2GRAY)
    nodes = detect_nodes(gray)
    scale = width / 500
    names = {
        n.id: _nearest((n.bbox[0] + n.bbox[2] / 2) / scale, (n.bbox[1] + n.bbox[3] / 2) / scale)
        for n in nodes
    }
    assert sorted(names.values()) == sorted(STEPS)
    found = {(names[a], names[b]) for a, b in detect_edges(gray, nodes)}
    assert found == {(a, b) for a, b, _ in EXPECTED}


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="needs Tesseract")
def test_words_in_steps_and_beside_arrows_are_read() -> None:
    pytest.importorskip("pytesseract")
    ok, png = cv2.imencode(".png", _chart(900, 90))
    assert ok
    flow = api.detect(png.tobytes())["flow"]
    label = {node["id"]: node["label"] for node in flow["nodes"]}
    assert {(label[e["from"]], label[e["to"]], e["label"]) for e in flow["edges"]} == EXPECTED
    code = api.write(flow, "python")["code"]
    assert 'if ctx.get("plugged_in") == "' in code
