"""Charts as people find them online: filled boxes, shadows, answers beside lines, no arrowheads."""

from __future__ import annotations

import shutil

import cv2
import numpy as np
import pytest

from diagram2code.schema import Node
from diagram2code.vision.detect_edges import detect_edges
from diagram2code.vision.detect_nodes import detect_nodes
from diagram2code.vision.preprocess import dark_on_light, is_paper, to_gray
from diagram2code.vision.shape_model import read_shapes
from diagram2code.vision.trace_arrows import trace_arrows
from diagram2code.web import api
from diagram2code.web.flow import place

BLUE, EDGE = (188, 129, 79), (150, 95, 40)
K = 3  # drawn large, then reduced, for smooth lines

TEA = {  # name: (kind, x, y, width, height)
    "Start": ("pill", 160, 90, 230, 58),
    "Fill kettle": ("box", 146, 172, 262, 64),
    "Boil kettle": ("box", 146, 257, 262, 64),
    "Boiled?": ("diamond", 131, 345, 292, 108),
    "Make tea": ("box", 146, 480, 262, 64),
    "End": ("pill", 160, 566, 230, 58),
}
TEA_ARROWS = [
    ("Start", "Fill kettle", [(277, 148), (277, 172)]),
    ("Fill kettle", "Boil kettle", [(277, 236), (277, 257)]),
    ("Boil kettle", "Boiled?", [(277, 321), (277, 345)]),
    ("Boiled?", "Boil kettle", [(131, 399), (82, 399), (82, 289), (146, 289)]),
    ("Boiled?", "Make tea", [(277, 453), (277, 480)]),
    ("Make tea", "End", [(277, 544), (277, 566)]),
]
SPLIT = {
    "Start": ("oval", 131, 10, 126, 62),
    "Input": ("slanted", 121, 116, 150, 60),
    "": ("diamond", 164, 204, 62, 62),
    "Left": ("box", 10, 292, 122, 62),
    "Right": ("box", 258, 292, 122, 62),
    "End": ("oval", 131, 400, 126, 60),
}
SPLIT_LINES = [
    ("Start", "Input", [(195, 72), (195, 116)]),
    ("Input", "", [(195, 176), (195, 204)]),
    ("", "Left", [(164, 235), (71, 235), (71, 292)]),
    ("", "Right", [(226, 235), (319, 235), (319, 292)]),
    ("Left", "End", [(71, 354), (71, 377), (195, 377), (195, 400)]),
    ("Right", "End", [(319, 354), (319, 377), (195, 377), (195, 400)]),
]


def _outline(kind: str, x: float, y: float, w: float, h: float) -> np.ndarray:
    turn = np.radians(np.arange(0, 360, 4))
    round_way = np.stack([np.cos(turn), np.sin(turn)], axis=1)
    middle, half = np.array([x + w / 2, y + h / 2]), np.array([w, h]) / 2
    if kind == "pill":
        return middle + np.sign(round_way) * (half - h / 2) + h / 2 * round_way
    if kind == "oval":
        return middle + half * round_way
    if kind == "diamond":
        return np.array([(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2)])
    lean = 22 if kind == "slanted" else 0
    return np.array([(x + lean, y), (x + w, y), (x + w - lean, y + h), (x, y + h)])


def _draw(
    steps: dict,
    arrows: list,
    size: tuple[int, int],
    *,
    fill: tuple = (255, 255, 255),
    edge: tuple = (179, 179, 179),
    ink: tuple = (0, 0, 0),
    heads: bool = True,
    shadow: bool = False,
    words: tuple = (),
) -> np.ndarray:
    img = np.full((size[1] * K, size[0] * K, 3), 255, np.uint8)

    def corners(points) -> np.ndarray:
        return np.rint(np.asarray(points, float) * K).astype(np.int32)

    def write(text: str, x: float, y: float, color: tuple) -> None:
        wide = cv2.getTextSize(text, 0, 0.62 * K, 4)[0][0]
        at = int(x * K - wide / 2), int((y + 6) * K)
        cv2.putText(img, text, at, 0, 0.62 * K, color, 4, cv2.LINE_AA)

    if shadow:
        for box in steps.values():
            cv2.fillPoly(img, [corners(_outline(*box) + 7)], (188, 188, 188), cv2.LINE_AA)
    for _, _, way in arrows:
        end, before = np.array(way[-1], float), np.array(way[-2], float)
        along = (end - before) / np.hypot(*(end - before))
        stop = end - 7 * along if heads else end
        cv2.polylines(img, [corners([*way[:-1], stop])], False, (0, 0, 0), 2 * K, cv2.LINE_AA)
        if heads:
            side = np.array([-along[1], along[0]])
            back = end - 10 * along
            head = corners([end, back + 5 * side, back - 5 * side])
            cv2.fillPoly(img, [head], (0, 0, 0), cv2.LINE_AA)
    for name, box in steps.items():
        points = corners(_outline(*box))
        cv2.fillPoly(img, [points], fill, cv2.LINE_AA)
        cv2.polylines(img, [points], True, edge, 2 * K, cv2.LINE_AA)
        write(name, box[1] + box[3] / 2, box[2] + box[4] / 2, ink)
    for text, x, y in words:
        write(text, x, y, (0, 0, 0))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _tea() -> np.ndarray:
    words = (("no", 57, 345), ("yes", 328, 464), ("Making tea", 277, 40))
    return _draw(TEA, TEA_ARROWS, (560, 650), fill=BLUE, edge=EDGE, ink=(255,) * 3, words=words)


def _split() -> np.ndarray:
    return _draw(SPLIT, SPLIT_LINES, (400, 480), heads=False, shadow=True)


def _names(nodes: list, steps: dict) -> dict[int, str]:
    def far(name: str, box: tuple) -> float:
        _, x, y, w, h = steps[name]
        return float(np.abs(np.array([x, y, w, h]) - box).max())

    names = {node.id: min(steps, key=lambda s: far(s, node.bbox)) for node in nodes}
    assert all(far(names[node.id], node.bbox) < 8 for node in nodes)
    return names


@pytest.mark.parametrize("chart", ["tea", "split"])
def test_all_boxes_and_arrows_are_found(chart: str) -> None:
    img, steps, arrows = (
        (_tea(), TEA, TEA_ARROWS) if chart == "tea" else (_split(), SPLIT, SPLIT_LINES)
    )
    gray = to_gray(img)
    nodes = detect_nodes(gray)
    names = _names(nodes, steps)
    assert sorted(names.values()) == sorted(steps)
    found = {(names[a], names[b]) for a, b in detect_edges(gray, nodes)}
    assert found == {(a, b) for a, b, _ in arrows}


def test_dark_boxes_keep_their_shape() -> None:
    gray = to_gray(_tea())
    named = read_shapes(gray, [box[1:] for box in TEA.values()])
    wanted = {"pill": "terminator", "box": "process", "diamond": "decision"}
    assert named == [wanted[box[0]] for box in TEA.values()]


def test_a_line_back_takes_its_own_way() -> None:
    gray = to_gray(_tea())
    nodes = detect_nodes(gray)
    ids = {name: i for i, name in _names(nodes, TEA).items()}
    ways = trace_arrows(gray, nodes, detect_edges(gray, nodes))
    back, down = (
        ways[(ids["Boiled?"], ids["Boil kettle"])],
        ways[(ids["Boil kettle"], ids["Boiled?"])],
    )
    assert (back["kind"], down["kind"]) == ("elbow", "straight")
    assert min(x for x, _ in back["path"]) < 90
    assert all(
        a[0] == b[0] or a[1] == b[1] for a, b in zip(back["path"], back["path"][1:], strict=False)
    )


def test_the_space_between_two_branches_is_not_a_step() -> None:
    steps = {
        "Ask?": ("diamond", 235, 20, 150, 90),
        "Left": ("box", 60, 190, 140, 60),
        "Right": ("box", 420, 190, 140, 60),
        "Both": ("box", 240, 420, 140, 60),
    }
    arrows = [
        ("Ask?", "Left", [(270, 86), (185, 189)]),
        ("Ask?", "Right", [(350, 86), (435, 189)]),
        ("Left", "dot", [(185, 251), (301, 334)]),
        ("Right", "dot", [(435, 251), (319, 334)]),
        ("dot", "Both", [(310, 350), (310, 419)]),
    ]
    img = _draw(steps, arrows, (620, 500), edge=(60, 40, 20))
    cv2.circle(img, (310, 340), 10, (0, 0, 0), -1, cv2.LINE_AA)
    boxes = [node.bbox for node in detect_nodes(to_gray(img))]
    assert len(boxes) == 5
    assert sum(w < 30 and h < 30 for _, _, w, h in boxes) == 1
    assert max(w * h for _, _, w, h in boxes) < 16000


def test_arrows_between_steps_in_frames_are_not_ruled_paper() -> None:
    steps = {
        name: ("box", x, 90, 110, 60) for name, x in (("A", 50), ("B", 230), ("C", 460), ("D", 640))
    }
    arrows = [(a, b, [(steps[a][1] + 110, 120), (steps[b][1], 120)]) for a, b in ("AB", "BC", "CD")]
    img = _draw(steps, arrows, (800, 220), edge=(60, 40, 20))
    for left, right in ((8, 382), (418, 792)):
        cv2.rectangle(img, (left, 8), (right, 212), (51, 170, 170), 1)
    gray = to_gray(img)
    # Which boxes are steps is not the question here.
    nodes = [Node(k, box[1:]) for k, box in enumerate(steps.values())]
    assert detect_edges(gray, nodes) == [(0, 1), (1, 2), (2, 3)]


def test_only_shadows_are_taken_out() -> None:
    plain = _draw(SPLIT, SPLIT_LINES, (400, 480))
    assert (to_gray(plain) == dark_on_light(cv2.cvtColor(plain, cv2.COLOR_BGR2GRAY))).all()
    shaded = to_gray(_split())
    # Right of the box "Left", and inside its outline.
    assert shaded[330, 136] > 250 and shaded[330, 131:133].min() < 210


def test_a_filled_chart_saved_as_jpeg_is_not_a_photo() -> None:
    filled = _tea()[80:640, 120:434]
    _, saved = cv2.imencode(".jpg", filled, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert not is_paper(to_gray(cv2.imdecode(saved, cv2.IMREAD_COLOR)))


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="needs Tesseract")
def test_answers_beside_lines_are_read_and_stay_in_place() -> None:
    pytest.importorskip("pytesseract")
    ok, png = cv2.imencode(".png", _tea())
    assert ok
    flow = api.detect(png.tobytes())["flow"]
    label = {node["id"]: node["label"] for node in flow["nodes"]}
    answers = {label[e["to"]]: e for e in flow["edges"] if label[e["from"]] == "Boiled?"}
    assert {to: e["label"] for to, e in answers.items()} == {"Boil kettle": "no", "Make tea": "yes"}
    assert np.hypot(answers["Boil kettle"]["at"][0] - 57, answers["Boil kettle"]["at"][1] - 345) < 9
    code = api.write(flow, "python")
    kept = {e["label"]: e.get("at") for e in code["flow"]["edges"] if e["label"]}
    assert kept == {e["label"]: e["at"] for e in answers.values()}


def test_a_place_is_kept_only_with_its_text() -> None:
    old = {
        "nodes": [{"id": i, "label": i, "bbox": [0, k * 90, 60, 40]} for k, i in enumerate("ab")],
        "edges": [
            {"from": "a", "to": "b", "label": "yes", "path": [[30, 40], [30, 90]], "at": [50, 65]}
        ],
    }
    for text, at in (("yes", [50, 65]), ("maybe", [50, 65]), ("", None)):
        new = {
            "nodes": [{"id": i, "label": i} for i in "ab"],
            "edges": [{"from": "a", "to": "b", "label": text}],
        }
        assert place(new, old)["edges"][0].get("at") == at
