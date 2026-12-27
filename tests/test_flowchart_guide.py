"""Every term of the flowchart guide survives the way through code, and the marks are read."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from diagram2code.schema import Node
from diagram2code.vision.detect_edges import detect_edges
from diagram2code.vision.detect_nodes import detect_nodes
from diagram2code.vision.find_bars import find_bars
from diagram2code.vision.read_context import read_context
from diagram2code.vision.shape_model import read_shapes
from diagram2code.vision.trace_arrows import trace_arrows
from diagram2code.web import api
from diagram2code.web.look import SHAPES

LANGUAGES = ("python", "javascript", "mermaid")


def _flow() -> dict:
    """A chart with every mark: a shape per step, all kinds of arrows, frames and notes."""
    ids = [f"step_{shape}" for shape in SHAPES]
    nodes = [
        {"id": i, "label": f"Label {k}", "bbox": [200 * (k % 6), 120 * (k // 6), 120, 60]}
        for k, i in enumerate(ids)
    ]
    for node, shape in zip(nodes, SHAPES, strict=True):
        node["shape"] = shape
    nodes[3]["note"] = "Check it twice"
    looks = [
        {},
        {"kind": "curved"},
        {"kind": "elbow", "stroke": "#b85450"},
        {"kind": "zigzag"},
        {"dashed": True},
        {"jump": True},
        {"omitted": True},
        {"continued": True},
    ]
    edges = [
        {"from": a, "to": b, "label": "", **looks[k % len(looks)]}
        for k, (a, b) in enumerate(zip(ids, ids[1:], strict=False))
    ]
    edges += [{"from": ids[-2], "to": ids[0], "label": "", "kind": "curved"}]
    frames = [
        {"kind": "group", "label": "Billing: part 1", "steps": ids[1:3], "bbox": [0, 0, 9, 9]},
        {"kind": "lane", "label": "Sales", "steps": ids[4:6], "bbox": [0, 0, 9, 9]},
        {"kind": "lane", "label": "Depot", "steps": ids[6:9], "bbox": [9, 0, 9, 9]},
        {"kind": "key", "label": "Dashed is optional", "steps": [], "bbox": [0, 0, 9, 9]},
    ]
    nodes[-2]["every"] = True
    return {"nodes": nodes, "edges": edges, "frames": frames}


def _plain(flow: dict) -> tuple:
    nodes = {
        n["id"]: (n["label"], n.get("shape") or "process", n.get("note"), bool(n.get("every")))
        for n in flow["nodes"]
    }
    marks = ("dashed", "jump", "omitted", "continued")
    edges = {
        (e["from"], e["to"]): (e.get("kind"), *(bool(e.get(m)) for m in marks), e.get("stroke"))
        for e in flow["edges"]
    }
    frames = sorted((f["kind"], f["label"], tuple(sorted(f["steps"]))) for f in flow["frames"])
    return nodes, edges, frames


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_mark_survives_the_code(language: str) -> None:
    flow = _flow()
    written = api.write(flow, language)
    back = _plain(written["flow"])
    expected = _plain(flow)
    for found, wanted in zip(back, expected, strict=True):
        assert found == wanted
    # Through another language and back is the same too.
    for other in LANGUAGES:
        assert _plain(api.write(written["flow"], other)["flow"]) == expected


@pytest.mark.parametrize("language", LANGUAGES)
def test_frames_follow_a_renamed_step_and_keep_their_place(language: str) -> None:
    written = api.write(_flow(), language)
    old = written["flow"]["nodes"][1]["id"]
    done = api.rename(written["code"], language, old, "Pay the bill", written["flow"])
    group = next(f for f in done["flow"]["frames"] if f["kind"] == "group")
    assert "pay_the_bill" in group["steps"] and old not in group["steps"]
    assert group["bbox"] == [0, 0, 9, 9]


def test_one_arrow_of_a_fork_can_be_changed() -> None:
    names = ("fork", "left", "right")
    nodes = [
        {"id": n, "label": n.title(), "bbox": [0, 90 * k, 99, 40]} for k, n in enumerate(names)
    ]
    nodes[0] |= {"shape": "bar", "every": True}
    edges = [{"from": "fork", "to": n, "label": ""} for n in names[1:]]
    for language in ("python", "javascript"):
        written = api.write({"nodes": nodes, "edges": edges}, language)
        assert "return [left, right]" in written["code"]
        look = {"kind": "curved", "label": ""}
        done = api.restyle(written["code"], language, ["fork", "left"], look, written["flow"])
        kinds = {e["to"]: e.get("kind") for e in done["flow"]["edges"]}
        assert kinds == {"left": "curved", "right": None}
        assert done["flow"]["nodes"][0]["every"]


# -- Pictures --------------------------------------------------------------------------------


def _page(height: int = 560, width: int = 700) -> np.ndarray:
    return np.full((height, width), 255, np.uint8)


def _box(img: np.ndarray, x: int, y: int, w: int = 130, h: int = 58) -> tuple[int, int, int, int]:
    cv2.rectangle(img, (x, y), (x + w, y + h), 0, 2)
    cv2.putText(img, "Step", (x + 40, y + 36), 0, 0.6, 0, 1, cv2.LINE_AA)
    return (x, y, w, h)


def _arrow(img: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> None:
    length = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    cv2.arrowedLine(img, a, b, 0, 2, cv2.LINE_AA, tipLength=12 / length)


def _dashes(img: np.ndarray, a: tuple[int, int], b: tuple[int, int], width: int = 2) -> None:
    length = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    for start in np.arange(0, length, 14):
        p, q = (
            np.array(a) + (np.array(b) - a) * min(s, length) / length for s in (start, start + 8)
        )
        cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), 0, width)


def _fork(kind: str) -> tuple[np.ndarray, list]:
    img = _page()
    boxes = [_box(img, 285, 30), _box(img, 120, 250), _box(img, 450, 250)]
    if kind == "bar":
        cv2.rectangle(img, (260, 160), (440, 170), 0, -1)
        top, bottom = 160, 171
    else:
        cv2.line(img, (260, 160), (440, 160), 0, 2)
        cv2.line(img, (260, 171), (440, 171), 0, 2)
        top, bottom = 159, 173
    _arrow(img, (350, 89), (350, top - 1))
    _arrow(img, (330, bottom), (200, 249))
    _arrow(img, (370, bottom), (500, 249))
    return img, boxes


@pytest.mark.parametrize("kind", ["bar", "parallel"])
def test_a_fork_is_a_step_with_two_ways_out(kind: str) -> None:
    img, boxes = _fork(kind)
    assert [name for _, name in find_bars(img, boxes, 58)] == [kind]
    nodes = detect_nodes(img)
    assert len(nodes) == 4
    shapes = read_shapes(img, [node.bbox for node in nodes])
    assert shapes.count(kind) == 1
    fork = nodes[shapes.index(kind)].id
    edges = detect_edges(img, nodes)
    assert len(edges) == 3
    assert sum(source == fork for source, _ in edges) == 2


def test_a_junction_dot_is_a_step_but_an_arrowhead_is_not() -> None:
    img = _page()
    boxes = [_box(img, 100, 40), _box(img, 460, 40), _box(img, 285, 330)]
    cv2.circle(img, (350, 210), 9, 0, -1, cv2.LINE_AA)
    cv2.line(img, (180, 99), (350, 210), 0, 2, cv2.LINE_AA)
    cv2.line(img, (510, 99), (350, 210), 0, 2, cv2.LINE_AA)
    cv2.line(img, (350, 210), (350, 318), 0, 2)
    cv2.fillPoly(img, [np.array([(341, 312), (359, 312), (350, 329)])], 0, cv2.LINE_AA)
    found = find_bars(img, boxes, 58)
    assert [name for _, name in found] == ["dot"]
    x, y, w, h = found[0][0]
    assert abs(x + w / 2 - 350) < 4 and abs(y + h / 2 - 210) < 4


def _column(img: np.ndarray, x: int = 100, joined: bool = True) -> dict[int, tuple]:
    boxes = {k: _box(img, x, 40 + 160 * k) for k in range(3)}
    for k in range(2):
        if joined or k == 0:
            _arrow(img, (x + 65, 99 + 160 * k), (x + 65, 199 + 160 * k))
    return boxes


def test_a_note_belongs_to_the_step_at_the_end_of_its_line() -> None:
    img = _page()
    boxes = _column(img)
    _dashes(img, (232, 229), (300, 229))
    cv2.polylines(img, [np.array([(316, 200), (302, 200), (302, 258), (316, 258)])], False, 0, 2)
    found = read_context(img, boxes, [(0, 1), (1, 2)], words=False)
    assert list(found.notes) == [1]
    assert not found.frames and not found.skips
    nodes = [Node(k, box) for k, box in boxes.items()]
    assert detect_edges(img, nodes) == [(0, 1), (1, 2)]


@pytest.mark.parametrize("dashed", [True, False])
def test_a_frame_is_a_group_of_the_steps_in_it(dashed: bool) -> None:
    img = _page()
    boxes = _column(img)
    corners = [(60, 170), (270, 170), (270, 445), (60, 445)]
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        _dashes(img, a, b) if dashed else cv2.line(img, a, b, 0, 2)
    found = read_context(img, boxes, [(0, 1), (1, 2)], words=False)
    assert [(f.kind, f.steps) for f in found.frames] == [("group", [1, 2])]


def test_lines_over_the_whole_chart_are_lanes() -> None:
    img = _page()
    boxes = {0: _box(img, 60, 60), 1: _box(img, 330, 60), 2: _box(img, 330, 380)}
    _arrow(img, (190, 89), (329, 89))
    _arrow(img, (395, 119), (395, 379))
    for x in (30, 260, 520):
        cv2.line(img, (x, 10), (x, 540), 0, 2)
    found = read_context(img, boxes, [(0, 1), (1, 2)], words=False)
    assert [(f.kind, f.steps) for f in found.frames] == [("lane", [0]), ("lane", [1, 2])]


def test_a_legend_is_not_a_step() -> None:
    img = _page()
    boxes = _column(img)
    cv2.rectangle(img, (400, 200), (620, 300), 0, 2)
    cv2.rectangle(img, (420, 250), (460, 276), 0, 2)
    cv2.putText(img, "Action", (490, 270), 0, 0.6, 0, 1, cv2.LINE_AA)
    boxes[3] = (420, 250, 40, 26)
    found = read_context(img, boxes, [(0, 1), (1, 2)], words=False)
    assert [f.kind for f in found.frames] == ["key"]
    assert found.extra == {3}


def test_three_dots_stand_for_steps_that_are_left_out() -> None:
    img = _page()
    boxes = _column(img, joined=False)
    for y in (296, 309, 322):
        cv2.circle(img, (165, y), 3, 0, -1, cv2.LINE_AA)
    assert read_context(img, boxes, [(0, 1)], words=False).skips == [(1, 2)]


def test_dashed_and_zigzag_arrows_and_jumps_are_followed() -> None:
    img = _page(620, 760)
    boxes = [
        _box(img, 60, 40), _box(img, 560, 40), _box(img, 60, 300), _box(img, 560, 300),
        _box(img, 310, 40), _box(img, 310, 470),
    ]  # fmt: skip
    _dashes(img, (125, 99), (125, 282))
    _arrow(img, (125, 283), (125, 299))
    cv2.polylines(img, [np.array([(625, 99), (612, 205), (640, 185), (627, 280)])], False, 0, 2)
    _arrow(img, (628, 270), (625, 299))
    # A level arrow that hops over an upright one.
    cv2.line(img, (190, 329), (364, 329), 0, 2)
    cv2.ellipse(img, (375, 329), (11, 11), 0, 180, 360, 0, 2, cv2.LINE_AA)
    _arrow(img, (386, 329), (559, 329))
    cv2.line(img, (375, 99), (375, 316), 0, 2)
    _arrow(img, (375, 338), (375, 469))
    nodes = [Node(k, box) for k, box in enumerate(boxes)]
    edges = detect_edges(img, nodes)
    assert edges == [(0, 2), (1, 3), (2, 3), (4, 5)]
    routes = trace_arrows(img, nodes, edges)
    assert routes[(0, 2)].get("dashed") and routes[(0, 2)]["kind"] == "straight"
    assert routes[(1, 3)]["kind"] == "zigzag"
    assert routes[(2, 3)].get("jump")
    assert not any(route.get("dashed") for edge, route in routes.items() if edge != (0, 2))


def test_connectors_with_the_same_letter_are_one_line() -> None:
    looks = {k: {"shape": s} for k, s in enumerate(("process", "circle", "circle", "process"))}
    edges = [(0, 1), (2, 3)]
    assert api._continued(looks, edges, {}) == [(1, 2)]
    assert api._continued(looks, edges, {1: "A", 2: "A"}) == [(1, 2)]
    assert api._continued(looks, edges, {1: "A", 2: "B"}) == []


def test_a_line_back_is_read_next_to_a_straight_arrow_but_a_word_is_not() -> None:
    img = _page()
    boxes = [_box(img, 80, 200), _box(img, 380, 200)]
    _arrow(img, (211, 229), (379, 229))
    cv2.putText(img, "No", (270, 218), 0, 0.6, 0, 1, cv2.LINE_AA)
    nodes = [Node(k, box) for k, box in enumerate(boxes)]
    assert detect_edges(img, nodes) == [(0, 1)]
    cv2.polylines(img, [np.array([(445, 199), (445, 130), (145, 130), (145, 180)])], False, 0, 2)
    _arrow(img, (145, 170), (145, 199))
    assert detect_edges(img, nodes) == [(0, 1), (1, 0)]
