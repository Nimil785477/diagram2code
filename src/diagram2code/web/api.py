# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""What the web app can ask for. Plain data in, plain data out."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from diagram2code.predictors.image_evidence import read_line_ends
from diagram2code.schema import Node
from diagram2code.vision.corners import join_corners
from diagram2code.vision.dashes import join_fine_dots
from diagram2code.vision.detect_edges import detect_edges
from diagram2code.vision.detect_nodes import detect_nodes
from diagram2code.vision.extract_labels import extract_edge_labels, extract_node_labels
from diagram2code.vision.frames import without_frames, without_lanes
from diagram2code.vision.learn_shapes import look_at
from diagram2code.vision.learn_shapes import recall as recall_shapes
from diagram2code.vision.patches import (
    arrows_on_patches,
    find_patches,
    is_on_line,
    words_on_patches,
)
from diagram2code.vision.preprocess import (
    dark_on_light,
    filled_boxes,
    fine_ink,
    flatten_to_bgr,
    is_paper,
    page_color,
    to_gray,
)
from diagram2code.vision.read_colors import line_colors, read_colors
from diagram2code.vision.read_context import Context, read_context
from diagram2code.vision.screens import fill_margin, find_buttons
from diagram2code.vision.shape_model import read_shapes
from diagram2code.vision.trace_arrows import trace_arrows
from diagram2code.vision.word_boxes import Words, find_word_boxes

from .flow import Flow, from_detection, mark_forks, place, to_name
from .look import KINDS, NODE_COLORS, SHAPES, check_color, read_node, write_arrow, write_node
from .mermaid import rename_mermaid, restyle_mermaid
from .read_code import CodeError, read_code
from .remove import cut, without
from .write_code import LANGUAGES, write_code

_POINTED_AT = 0.4  # how clear the arrowhead at such a step is, from 0 to 1, at least
_SIGNS = {"=", "==", "!=", "+", "-", "*", "/", "%", "&", "<", ">", "<=", ">=", "≤", "≥"}
# A name, a sign and a number, a name or a sum, as in i = 0, x>10 and c = c + 1
_FORMULA = re.compile(
    r"([A-Za-z]\w{0,11})\s*(==|!=|<=|>=|[=<>≤≥])\s*(-?\w+(?:\s*[-+*/%†]\s*\w+|[\]|])?)"
)
_MARK = 0.4  # size of a mark that is no step next to that of a step, at most
_LEGEND = re.compile(r"(legend\w*|leyenda|key|notes?|nota)\s*(:|\n|$)", re.IGNORECASE)
_BORDER = 30  # levels between the page and the border of a frame, at least
_DOTTED = 90  # tone of a line through a row of fine dots
# Symbols without words, or with corners that the space around words does not have.
_NEVER_WORDS = {"bar", "dot", "parallel", "circle", "sum", "or", "extract", "merge", "sort"}
_STEP_SIZE = 0.8  # width and height of a step next to the others, at least. Words take less
MOST_CODE = 400_000  # characters. Longer text is not a flowchart


class RequestError(ValueError):
    """Something the person can fix, in words meant for them."""


def detect(image: bytes) -> dict[str, Any]:
    """Read the flow in an image."""
    raw = np.frombuffer(image, dtype=np.uint8)
    decoded = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    if decoded is None:
        raise RequestError("This file is not an image that can be read. Try a PNG or JPEG.")
    bgr = flatten_to_bgr(decoded)
    if not is_paper(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)):
        bgr = fill_margin(bgr)
    gray = to_gray(bgr)
    nodes = detect_nodes(gray)
    if not nodes:
        raise RequestError("No boxes found. Use a picture where each step has a clear outline.")
    shown = bgr
    if not is_paper(gray):
        shown = without_lanes(bgr, [node.bbox for node in nodes])
        if shown is not bgr:
            gray = to_gray(shown)
            nodes = detect_nodes(gray) or nodes
    unframed = lines = plain = gray
    patches: list[tuple[int, int, int, int]] = []
    drawn, dotted = shown, None
    if not is_paper(gray):
        as_is = cv2.cvtColor(shown, cv2.COLOR_BGR2GRAY)
        plain = dark_on_light(as_is)
        unframed = without_frames(gray, plain, [node.bbox for node in nodes])
        if unframed is not gray:
            gone = (unframed != gray) & (gray < int(np.bincount(gray.ravel()).argmax()) - _BORDER)
            nodes = _all_steps(detect_nodes(unframed), nodes, gone)
        nodes, patches = _apart(plain, nodes)
        dotted = join_fine_dots(fine_ink(unframed), [*(n.bbox for n in nodes), *patches])
        lines = np.where(dotted, np.minimum(unframed, _DOTTED), unframed)
        corners = join_corners(fine_ink(lines), [*(n.bbox for n in nodes), *patches])
        lines = np.where(corners, np.minimum(lines, _DOTTED), lines)
        lines = arrows_on_patches(lines, plain, patches)
        changed = (lines != gray)[..., None]
        tones = lines if np.array_equal(plain, as_is) else 255 - lines
        drawn = np.where(changed, tones[..., None], shown)
    nodes, edges, words = _with_words(drawn, lines, nodes, patches)
    if not is_paper(gray):
        buttons = find_buttons({n.id: n.bbox for n in nodes}, edges, gray.shape)
        nodes = [node for node in nodes if node.id not in buttons]
        edges = [edge for edge in edges if not set(edge) & buttons]
        words = [w for w in words if not {w.box, w.before, w.after} & buttons]
    context = read_context(gray, {node.id: node.bbox for node in nodes}, edges)
    if context.extra:
        nodes = [node for node in nodes if node.id not in context.extra]
        edges = [edge for edge in edges if not set(edge) & context.extra]
    skipped = {frozenset(pair) for pair in context.skips}
    edges = [edge for edge in edges if frozenset(edge) not in skipped]
    routes = trace_arrows(lines, nodes, edges, dotted)
    paths = {edge: route["path"] for edge, route in routes.items()}
    trails = {edge: route.pop("trail") for edge, route in routes.items()}
    places: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    texts = extract_edge_labels(
        words_on_patches(unframed, plain, patches), nodes, edges, trails, places, patches
    )
    for edge, (x, y, w, h) in places.items():
        if edge in routes:
            routes[edge]["at"] = [round(x + w / 2), round(y + h / 2)]
    strokes = line_colors(bgr, [_along(path) for path in paths.values()])
    for route, color in zip(routes.values(), strokes, strict=True):
        if color:
            route["stroke"] = color
        if route["kind"] == "straight":
            del route["kind"]
    boxes = [node.bbox for node in nodes]
    page, colors = read_colors(bgr, boxes)
    shapes = read_shapes(gray, boxes)
    looks = {
        node.id: {"shape": shape, **look}
        for node, shape, look in zip(nodes, shapes, colors, strict=True)
    }
    seen = dict(zip((n.id for n in nodes), look_at(gray, boxes, shapes), strict=True))
    letters = {i for i, look in looks.items() if look["shape"] in ("circle", "offpage", "dot")}
    labels = _labels(bgr, nodes, letters)
    for word in words:
        box = next(node.bbox for node in nodes if node.id == word.box)
        text = _tight_text(bgr, box)
        if text is not None:
            labels[word.box] = text
    for i, look in looks.items():  # a dark circle with a letter in it is not a junction
        if look["shape"] == "dot" and re.fullmatch(r"[A-Z0-9]{1,2}", labels.get(i, "")):
            look["shape"] = "circle"
        elif look["shape"] == "dot":
            labels.pop(i, None)
    nodes, edges = _join_words(words, nodes, edges, labels, texts, routes, looks)
    kept = {node.id for node in nodes}
    skips = [pair for pair in context.skips if set(pair) <= kept]
    routes |= {pair: {"omitted": True} for pair in skips}
    continued = _continued(looks, edges, labels)
    routes |= {pair: {"continued": True} for pair in continued}
    linked = {i for edge in [*edges, *skips, *continued] for i in edge}
    extra = set() if is_paper(gray) else _decoration(nodes, linked, labels)
    nodes = [node for node in nodes if node.id not in extra]
    for frame in context.frames:
        frame.steps = [i for i in frame.steps if i not in extra]
    for node in nodes:
        look = looks[node.id]
        if look["shape"] in ("bar", "dot"):  # solid, so its inside is what is drawn
            look["stroke"] = look.pop("fill", look.get("stroke", "black"))
    nodes = [
        Node(node.id, _with_tail(node.bbox)) if looks[node.id]["shape"] == "reel" else node
        for node in nodes
    ]
    height, width = gray.shape
    flow = from_detection(
        nodes,
        [*edges, *skips, *continued],
        labels,
        texts,
        looks=looks,
        routes=routes,
        page=page,
        notes=context.notes,
        frames=_frames(context),
    )
    at = {tuple(node.bbox): seen[node.id] for node in nodes}
    symbols = {node["id"]: at.get(tuple(node["bbox"])) for node in flow["nodes"]}
    return {
        "flow": flow,
        "size": [int(width), int(height)],
        # What a person can teach by correcting it. The app keeps it, nothing else needs it.
        "seen": {name: symbol._asdict() for name, symbol in symbols.items() if symbol},
    }


def _all_steps(found: list[Node], before: list[Node], gone: np.ndarray) -> list[Node]:
    """
    The steps found without the frames, with those found before that had no part in a frame.

    `gone` is the mask of the borders of frames.
    """
    steps = list(found)
    for node in before:
        x, y, w, h = node.bbox
        part = gone[max(y - 2, 0) : y + h + 2, max(x - 2, 0) : x + w + 2]
        rims = (part[:5], part[-5:], part[:, :5].T, part[:, -5:].T)
        if any(_overlap(node.bbox, other.bbox) for other in found):
            continue
        if max(float(rim.mean(axis=1).max()) for rim in rims) < 0.5:
            steps.append(Node(max((n.id for n in steps), default=-1) + 1, node.bbox))
    return steps


def _apart(
    plain: np.ndarray, nodes: list[Node]
) -> tuple[list[Node], list[tuple[int, int, int, int]]]:
    """The steps and the patches with the words of arrows. Arrows around such words are no step."""
    sizes = [node.bbox for node in nodes]
    around = set()
    for x, y, w, h in find_patches(plain, sizes, anywhere=True):
        for node in nodes:
            a, b, c, d = node.bbox
            within = a < x and b < y and x + w < a + c and y + h < b + d
            if within and 2 * w * h < c * d and is_on_line(plain, (x, y, w, h)):
                around.add(node.id)
    if len(around) < len(nodes):
        nodes = [node for node in nodes if node.id not in around]
    return nodes, find_patches(plain, [node.bbox for node in nodes])


def _decoration(nodes: list[Node], linked: set[int], labels: dict[int, str]) -> set[int]:
    """
    Boxes without any arrow that are no steps, in a chart where most boxes have one.

    Those are small marks without words, such as a logo, the headings of lanes, which touch each
    other in a row, and a legend.
    """
    if len(linked) < max(2, 0.4 * len(nodes)):
        return set()
    usual = float(np.median([node.bbox[2] * node.bbox[3] for node in nodes if node.id in linked]))
    alone = [node for node in nodes if node.id not in linked]
    extra = set()
    for node in alone:
        words = labels.get(node.id, "")
        if not words and node.bbox[2] * node.bbox[3] < _MARK * usual:
            extra.add(node.id)
        elif _LEGEND.match(words):
            extra.add(node.id)
        for other in alone:
            (x, y, w, h), (x1, y1, w1, h1) = node.bbox, other.bbox
            in_row = abs(y - y1) < 5 and abs(h - h1) < 6 and 0 <= abs(x - x1) - min(w, w1) < 8
            in_column = abs(x - x1) < 5 and abs(w - w1) < 6 and 0 <= abs(y - y1) - min(h, h1) < 8
            if other is not node and (in_row or in_column):
                extra |= {node.id, other.id}
    return extra


def _with_words(
    bgr: np.ndarray,
    gray: np.ndarray,
    nodes: list[Node],
    patches: list[tuple[int, int, int, int]],
) -> tuple[list[Node], list[tuple[int, int]], list[Words]]:
    """
    The steps, the arrows, and which of the boxes only hold the words of an arrow.

    Filled boxes that were not found as steps are tried as well. They stay if they turn out to be
    one or the other. Those on `patches` are known to be words.
    """
    if is_paper(gray):
        return nodes, detect_edges(gray, nodes), []
    known = [*(node.bbox for node in nodes), *patches]
    more: list[Node] = []
    outlined: set[int] = set()
    large: set[int] = set()  # steps that were found by their fill alone
    # Without an outline, the words in a box would seem to belong to the arrow that ends there.
    plain = gray.copy()
    for box, has_outline in filled_boxes(bgr):
        if not has_outline:
            x, y, w, h = box
            plain[y : y + h, x : x + w] = 255
            cv2.rectangle(plain, (x, y), (x + w - 1, y + h - 1), 40, 2)
        if any(_overlap(box, other) for other in known) or not _has_ink(bgr, box):
            continue
        node = Node(max(n.id for n in [*nodes, *more]) + 1, box)
        more.append(node)
        if has_outline:
            outlined.add(node.id)
    everything = [*nodes, *more]
    records = [{"id": str(n.id), "bbox": list(n.bbox)} for n in everything]
    joined = {(int(a), int(b)): ends for (a, b), ends in read_line_ends(plain, records).items()}
    edges = detect_edges(plain, everything)
    _, colors = read_colors(bgr, [n.bbox for n in everything])
    page = page_color(bgr)
    fills = {n.id: _fill_of(look, page) for n, look in zip(everything, colors, strict=True)}
    marks = {
        n.id
        for n, shape in zip(
            everything, read_shapes(gray, [n.bbox for n in everything]), strict=True
        )
        if shape in _NEVER_WORDS
    }
    boxes = {n.id: n.bbox for n in everything}
    words = find_word_boxes(boxes, fills, joined, edges, marks)
    kept = {n.id for n in nodes} | {w.box for w in words} | outlined
    # In a chart where every step has its own colour, one that is as large as the others is a step.
    steps = [box for i, box in boxes.items() if i not in {w.box for w in words}]
    if steps:
        wide, high = (_STEP_SIZE * float(np.median([box[k] for box in steps])) for k in (2, 3))
        words = [w for w in words if boxes[w.box][2] < wide or boxes[w.box][3] < high]
        # So is a large box with words that an arrow points at, such as a black database.
        ends = [(a, *at) for (a, _), at in joined.items()]
        ends += [(b, at_b, at_a) for (_, b), (at_a, at_b) in joined.items()]
        reached = {i for i, here, there in ends if here > max(_POINTED_AT, 3 * there)}
        large = {n.id for n in more if boxes[n.id][3] >= high and boxes[n.id][2] >= 0.6 * wide}
        large &= reached
        kept |= large
    # An arrow from or to something that is no step has no words.
    while lost := {w.box for w in words if not {w.before, w.after} <= kept}:
        words = [w for w in words if w.box not in lost]
        kept -= lost - {n.id for n in nodes} - outlined - large
    if len(kept) < len(everything) or not words and not np.array_equal(plain, gray):
        everything = [n for n in everything if n.id in kept]
        # Arrows to steps that are solid are only clear next to an outline, the others as drawn.
        added = [edge for edge in edges if set(edge) & large and set(edge) <= kept]
        edges = detect_edges(gray, [n for n in everything if n.id not in large])
        edges += added
    return everything, edges, words


def _overlap(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def _has_ink(bgr: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    """True if something is written in the box."""
    x, y, w, h = box
    inside = bgr[y + h // 6 : y + h - h // 6, x + w // 12 : x + w - w // 12].reshape(-1, 3)
    return bool(inside.size) and int(np.ptp(inside, axis=0).max()) > 50


def _fill_of(look: dict[str, str], page: np.ndarray) -> np.ndarray:
    if "fill" not in look:
        return page
    return np.array([int(look["fill"][i : i + 2], 16) for i in (5, 3, 1)])


def _tight_text(bgr: np.ndarray, box: tuple[int, int, int, int]) -> str | None:
    """Text on a patch without an outline, which it may fill up to the edge. None otherwise."""
    x, y, w, h = box
    patch = bgr[y : y + h, x : x + w]
    fill = page_color(patch)
    rim = np.concatenate([patch[0], patch[-1], patch[:, 0], patch[:, -1]]).astype(int)
    if (np.abs(rim - fill).max(axis=1) < 40).mean() < 0.75:
        return None
    room = max(h // 4, 6)
    wide = cv2.copyMakeBorder(
        patch, room, room, room, room, cv2.BORDER_CONSTANT, value=[int(v) for v in fill]
    )
    node = Node(0, (0, 0, wide.shape[1], wide.shape[0]))
    return extract_node_labels(wide, [node]).get(0, "")


def _join_words(
    words: list[Words],
    nodes: list[Node],
    edges: list[tuple[int, int]],
    labels: dict[int, str],
    texts: dict[tuple[int, int], str],
    routes: dict[tuple[int, int], dict],
    looks: dict[int, dict],
) -> tuple[list[Node], list[tuple[int, int]]]:
    """Make one arrow with words of every box that only holds the words of an arrow."""
    left = list(words)
    while left:
        word = left.pop(0)
        # Where words follow words, the rest of the arrow goes on from the step before them.
        left = [
            replace(
                other,
                before=word.before if other.before == word.box else other.before,
                after=word.after if other.after == word.box else other.after,
            )
            for other in left
        ]
        box = next(node.bbox for node in nodes if node.id == word.box)
        middle = [round(box[0] + box[2] / 2), round(box[1] + box[3] / 2)]
        pieces = []
        for a, b in ((word.before, word.box), (word.box, word.after)):
            route = routes.pop((a, b), None)
            back = routes.pop((b, a), None)
            if route is None and back is not None:
                route = {**back, "path": back["path"][::-1]}
            pieces.append(route or {"path": [middle, middle]})
        first, second = pieces
        path = [*first["path"][:-1], middle, *second["path"][1:]]
        kinds = [p["kind"] for p in pieces if "kind" in p]
        kind = kinds[0] if kinds else None if _is_level(path) else "elbow"
        route = {**second, **first, "path": path, "at": middle, "kind": kind}
        if kind is None:
            route = {**route, "path": [path[0], path[-1]]}
            del route["kind"]
        edges = [e for e in edges if word.box not in e]
        text = labels.pop(word.box, "") or texts.get((word.before, word.box), "")
        ways = [(word.before, word.after)]
        for way in [*ways, *([ways[0][::-1]] if word.is_double else [])]:
            if way not in edges:
                edges.append(way)
            routes[way] = route if way == ways[0] else {**route, "path": path[::-1]}
            if text:
                texts[way] = text
    gone = {word.box for word in words}
    for i in gone:
        looks.pop(i, None)
    return [node for node in nodes if node.id not in gone], edges


def _is_level(path: list) -> bool:
    """True if a path is one straight line."""
    points = np.array(path, float)
    along = points[-1] - points[0]
    length = max(float(np.hypot(*along)), 1.0)
    away = np.abs((points - points[0]) @ np.array([-along[1], along[0]])) / length
    return float(away.max()) < 0.05 * length + 2


def _with_tail(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """The box of a reel is often found without the line at its foot."""
    x, y, w, h = box
    return (x, y, max(w, round(1.33 * h)), h)


def _frames(context: Context) -> list[dict[str, Any]]:
    return [
        {
            "kind": frame.kind,
            "label": frame.label,
            "steps": [] if frame.kind == "key" else frame.steps,
            "bbox": [int(round(v)) for v in frame.box],
        }
        for frame in context.frames
    ]


def _continued(
    looks: dict[int, dict], edges: list[tuple[int, int]], labels: dict[int, str]
) -> list[tuple[int, int]]:
    """
    Pairs of connectors that stand for one line: the flow ends in one and goes on from the other.

    Both have the same letter. Without readable letters, there must be only one such pair, in two
    parts of a chart that nothing else joins. Else they are its start and its end.
    """
    sources, targets = {a for a, _ in edges}, {b for _, b in edges}
    pairs = []
    for shape in ("circle", "offpage"):
        marks = [i for i, look in looks.items() if look["shape"] == shape]
        ends = [i for i in marks if i in targets and i not in sources]
        begins = [i for i in marks if i in sources and i not in targets]
        if len(ends) == len(begins) == 1:
            first, second = labels.get(ends[0], ""), labels.get(begins[0], "")
            apart = ends[0] not in _reached(begins[0], edges)
            alone = not sources - targets - {begins[0]}  # the only start that the chart has
            same = first.lower() == second.lower()
            if apart and (same or not first or not second) or same and first and not alone:
                pairs.append((ends[0], begins[0]))
            continue
        for i in ends:
            same = [k for k in begins if labels.get(i) and labels.get(k) == labels[i]]
            if len(same) == 1:
                pairs.append((i, same[0]))
    return pairs


def _reached(start: int, edges: list[tuple[int, int]]) -> set[int]:
    """All steps that the arrows lead to from one step."""
    found, waiting = set(), [start]
    while waiting:
        at = waiting.pop()
        ahead = {b for a, b in edges if a == at} - found
        found |= ahead
        waiting += ahead
    return found


def _along(path: list) -> np.ndarray:
    """Points spread over a path, away from its ends."""
    points = np.array(path, float)
    steps = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0.15, 0.7, 12) * steps[-1]
    return np.stack([np.interp(at, steps, points[:, k]) for k in (0, 1)], axis=1)


def _labels(bgr: np.ndarray, nodes: list[Node], letters: set[int]) -> dict[int, str]:
    """Text in the boxes, if the optional OCR extra is installed. `letters` may have only one."""
    found = {}
    # In a photo, one or two letters are often strokes that belong to something else.
    drawn = not is_paper(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    for key, text in extract_node_labels(bgr, nodes).items():
        if drawn and re.fullmatch(r"[A-Za-z0-9]{1,2}", text):
            found[key] = text
            continue
        mark = re.fullmatch(r"\W*(\w{1,2})\W*", text) if key in letters else None
        found[key] = mark[1].upper() if mark else _clean(text)
    return {key: text for key, text in found.items() if text}


def _clean(text: str) -> str:
    """Drop what is not a label: stray marks, and strokes read as a letter or two."""
    parts = text.split()
    words = [
        word
        for i, word in enumerate(parts)
        if any(c.isalnum() for c in word) or word in _SIGNS and 0 < i < len(parts) - 1
    ]
    formula = _FORMULA.fullmatch(" ".join(words).strip("|_~*'\"`“”‘’., "))
    if formula:
        return _formula(*formula.groups())
    if len(words) > 1 and len(words[0]) == 1 and words[0].islower():
        words = words[1:]
    label = " ".join(words).strip("|<>_-—~=*'\"`“”‘’.,:;/\\ ")
    letters = sum(c.isalnum() for c in label)
    return label if letters >= 3 and letters >= 0.6 * len(label.replace(" ", "")) else ""


def _formula(name: str, sign: str, value: str) -> str:
    """A short formula such as c = c + 1, with even spaces. A plus is often read as a t."""
    step = re.fullmatch(rf"{re.escape(name)}\s*[+t†]{{1,2}}\s*([1lI|\]]|\d+)", value)
    if sign == "=" and step:
        value = f"{name} + {step[1] if step[1].isdigit() else 1}"
    return f"{name} {sign} {value}"


def write(flow: Flow, language: str) -> dict[str, Any]:
    """Code for a flow, and the flow with the line of every step."""
    _check_language(language)
    code = write_code(flow, language)
    return {"code": code, "flow": place(read_code(code, language), flow)}


def read(code: str, language: str, previous: Flow | None = None) -> dict[str, Any]:
    """The flow in some code, or what stops it from being read."""
    _check_language(language)
    if len(code) > MOST_CODE:
        raise RequestError("This code is too long to be a flowchart.")
    try:
        return {"flow": place(read_code(code, language), previous)}
    except CodeError as error:
        return {"problem": {"message": str(error), "line": error.line}}


def check(code: str, language: str, flow: Flow) -> dict[str, Any]:
    """
    Test the code against the diagram: {"right": bool, "message": str}.

    Only code just as this app writes it is run. Code with anything else in it could do anything
    on this computer, so it is read and compared, but not run.
    """
    from diagram2code.check_code import CannotRunError, check_code, compare

    _check_language(language)
    try:
        found = read_code(code, language)
    except CodeError as error:
        return {"right": False, "message": f"Line {error.line}. {error}"}
    is_ours = write_code(place(found, flow), language) == code
    why = ""
    if is_ours and language != "mermaid":
        try:
            report = check_code(flow, code, language)
        except CannotRunError as error:
            report, why = compare(flow, code, language), f" It was not run. {error}"
    else:
        report = compare(flow, code, language)
        why = "" if is_ours else " It was read, not run, because it has code of your own in it."
    if not report.is_right:
        more = len(report.problems) - 1
        rest = f" And {more} more." if more else ""
        return {"right": False, "message": report.problems[0] + rest}
    runs = f"{report.runs} run{'' if report.runs == 1 else 's'}"
    tried = f" {runs} took every arrow." if report.runs else ""
    if report.runs and report.walked < report.arrows:
        tried = f" {runs} took {report.walked} of {report.arrows} arrows."
    return {"right": True, "message": f"The code matches the diagram.{tried}{why}"}


def rename(code: str, language: str, node_id: str, label: str, previous: Flow) -> dict[str, Any]:
    """Give a step a new label, and rename its function everywhere."""
    _check_language(language)
    label = " ".join(label.split()).replace('"', "'").replace("*/", "").replace("\\", "/")
    if not label:
        raise RequestError("Type a name for the step.")
    taken = {node["id"] for node in previous["nodes"]} - {node_id}
    if language == "mermaid":
        renamed, name = rename_mermaid(code, node_id, label, taken)
        return {"code": renamed, **read(renamed, language, _moved(previous, node_id, name))}
    name = to_name(label, taken)
    renamed = re.sub(rf"\b{re.escape(node_id)}\b", name, code)
    if language == "python":
        pattern = rf'(def {re.escape(name)}\(ctx\):\n)(\s*)"""[^"]*"""'
        renamed, count = re.subn(pattern, lambda m: f'{m[1]}{m[2]}"""{label}"""', renamed)
        if not count:
            pattern = rf"(def {re.escape(name)}\(ctx\):)"
            renamed = re.sub(pattern, lambda m: f'{m[1]}\n    """{label}"""', renamed)
    else:
        head = rf"((?:(?:async\s+)?function|const|let|var)\s+{re.escape(name)}\b)"
        renamed, count = re.subn(
            rf"/\*\*(?:(?!\*/).)*\*/(\s*){head}",
            lambda m: f"/** {label} */{m[1]}{m[2]}",
            renamed,
            flags=re.S,
        )
        if not count:
            renamed = re.sub(head, lambda m: f"/** {label} */\n{m[1]}", renamed, count=1)

    return {"code": renamed, **read(renamed, language, _moved(previous, node_id, name))}


def restyle(code: str, language: str, target: Any, look: dict, previous: Flow) -> dict[str, Any]:
    """
    Change how one step or arrow looks. `target` is a step id or [from, to].

    `look` replaces all of its look: shape, fill, stroke and text for a step, and kind, dashed,
    stroke and label for an arrow.
    """
    _check_language(language)
    flow = read(code, language, previous).get("flow")
    if flow is None:
        raise RequestError("Fix the marked line first.")
    is_step = isinstance(target, str)
    items = flow["nodes"] if is_step else flow["edges"]
    item = next(
        (i for i in items if (i.get("id") if is_step else [i.get("from"), i.get("to")]) == target),
        None,
    )
    if item is None:
        raise RequestError("This part of the diagram is no longer in the code.")
    was = {**item}
    for key in ("shape", "kind", "dashed", *NODE_COLORS):
        item.pop(key, None)
    item.update(_checked(look, is_step))
    if item.get("kind", "straight") != was.get("kind", "straight"):
        item.pop("path", None)
        item.pop("at", None)
    if language == "mermaid":
        changed = restyle_mermaid(code, target, item)
    elif is_step:
        exits = sum(edge["from"] == target for edge in flow["edges"])
        is_choice = exits > 1 and not item.get("every")
        changed = _with_look(code, language, item["line"], write_node(item, is_choice))
    else:
        # The condition of a branch may already say the text. Then it is not repeated.
        for note in (write_arrow({**item, "label": ""}), write_arrow(item)):
            changed = _with_note(code, language, item["line"], target[1], note)
            edges = read(changed, language)["flow"]["edges"]
            if any([e["from"], e["to"], e["label"]] == [*target, item["label"]] for e in edges):
                break
    return {"code": changed, **read(changed, language, flow)}


def turn(code: str, language: str, arrow: list[str], previous: Flow) -> dict[str, Any]:
    """Make one arrow point the other way. `arrow` is [from, to]."""
    _check_language(language)
    flow = read(code, language, previous).get("flow")
    if flow is None:
        raise RequestError("Fix the marked line first.")
    if write_code(flow, language) != code:
        raise RequestError(
            "Turn this arrow in the code. It has code of your own, which would be lost."
        )
    ways = [[edge["from"], edge["to"]] for edge in flow["edges"]]
    if arrow not in ways:
        raise RequestError("This part of the diagram is no longer in the code.")
    if arrow[::-1] in ways:
        raise RequestError("There is an arrow back already.")
    edge = flow["edges"][ways.index(arrow)]
    edge["from"], edge["to"] = edge["to"], edge["from"]
    if edge.get("path"):
        edge["path"] = edge["path"][::-1]
    return write(mark_forks(flow), language)


def remove(code: str, language: str, target: Any, previous: Flow) -> dict[str, Any]:
    """
    Take a step, an arrow or a frame out. `target` is a step id, [from, to] or {"frame": position}.

    The answer also has "joined": the two steps that are joined now that a step between is gone.
    """
    _check_language(language)
    flow = read(code, language, previous).get("flow")
    if flow is None:
        raise RequestError("Fix the marked line first.")
    if isinstance(target, dict):
        is_there = target.get("frame") in range(len(flow.get("frames") or []))
    elif isinstance(target, list):
        is_there = target in [[edge["from"], edge["to"]] for edge in flow["edges"]]
    else:
        is_there = target in [node["id"] for node in flow["nodes"]]
    if not is_there:
        raise RequestError("This part of the diagram is no longer in the code.")
    if isinstance(target, str) and len(flow["nodes"]) == 1:
        raise RequestError("This is the only step, so it has to stay.")
    left, joined = without(flow, target)
    if language == "mermaid" or write_code(flow, language) == code:
        return {**write(left, language), "joined": joined}
    changed = cut(code, language, target, flow, left, joined[1] if joined else "")
    found = read(changed, language, left).get("flow") if changed is not None else None
    if found is None or _ways(found) != _ways(left):
        raise RequestError("Delete this in the code. It has code of your own around it.")
    return {"code": changed, "flow": found, "joined": joined}


def _ways(flow: Flow) -> tuple[set, set, int]:
    """What a flow says, without its looks."""
    edges = {(edge["from"], edge["to"]) for edge in flow["edges"]}
    return {node["id"] for node in flow["nodes"]}, edges, len(flow.get("frames") or [])


def recall(symbols: dict[str, Any], lessons: list) -> dict[str, Any]:
    """The names of the symbols in a picture that a person has taught before."""
    found = recall_shapes(symbols, lessons)
    return {"shapes": {key: shape for key, shape in found.items() if shape in SHAPES}}


def _checked(look: dict, is_step: bool) -> dict[str, Any]:
    """Only what a step or an arrow can have, and only values that mean something."""
    clean: dict[str, Any] = {}
    for key in NODE_COLORS if is_step else ("stroke",):
        if look.get(key):
            try:
                clean[key] = check_color(str(look[key]), 1)
            except CodeError as error:
                raise RequestError(str(error)) from None
    if is_step and look.get("shape") in SHAPES:
        clean["shape"] = look["shape"]
    if not is_step:
        if look.get("kind") in KINDS[1:]:
            clean["kind"] = look["kind"]
        if look.get("dashed"):
            clean["dashed"] = True
        label = re.sub(r"[@\r\n\\]|\*/", " ", str(look.get("label") or ""))
        clean["label"] = " ".join(label.split())[:48]
    return clean


def _with_look(code: str, language: str, line: int, look: str) -> str:
    """The code with another comment above the step in this line."""
    sign = "#" if language == "python" else "//"
    lines = code.split("\n")
    at = line - 1
    while at > 0 and lines[at - 1].lstrip().startswith((sign, "@", "/**", "*")):
        at -= 1
    for i in range(at, line - 1):
        text = lines[i].strip()
        if text.startswith(sign) and read_node(text[len(sign) :], i + 1) is not None:
            lines[i : i + 1] = [f"{sign} {look}"] if look else []
            return "\n".join(lines)
    if look:
        lines.insert(at, f"{sign} {look}")
    return "\n".join(lines)


def _with_note(code: str, language: str, line: int, target: str, note: str) -> str:
    """The code with another comment after a return in this line."""
    sign = "#" if language == "python" else "//"
    lines = code.split("\n")
    line = _one_per_line(lines, line, target)
    item = re.match(rf"(\s*{re.escape(target)}\b,?)\s*(?:{sign}.*)?$", lines[line - 1])
    found = item or re.match(
        rf"(.*\breturn\b.*?\b{re.escape(target)}\b[^#\n]*?)\s*(?:{sign}.*)?$", lines[line - 1]
    )
    if not found:
        raise RequestError("Change this arrow in the code. Its line has more than one step in it.")
    lines[line - 1] = f"{found[1]}{'  #' if sign == '#' else ' //'} {note}" if note else found[1]
    return "\n".join(lines)


def _one_per_line(lines: list[str], line: int, target: str) -> int:
    """Give every step of `return [a, b]` a line of its own, for the comment. The new line."""
    found = re.match(r"(\s*)return \[([\w\s,]+)\](;?)\s*$", lines[line - 1])
    names = re.findall(r"\w+", found[2]) if found else []
    if len(names) < 2 or target not in names:
        return line
    inner = found[1] + ("  " if found[3] else "    ")
    new = [f"{found[1]}return [", *(f"{inner}{name}," for name in names), f"{found[1]}]{found[3]}"]
    lines[line - 1 : line] = new
    return line + 1 + names.index(target)


def _moved(flow: Flow, node_id: str, name: str) -> Flow:
    nodes = [{**n, "id": name} if n["id"] == node_id else n for n in flow["nodes"]]
    edges = [{**e, **{k: name for k in ("from", "to") if e[k] == node_id}} for e in flow["edges"]]
    frames = [
        {**f, "steps": [name if i == node_id else i for i in f["steps"]]}
        for f in flow.get("frames", [])
    ]
    return {**flow, "nodes": nodes, "edges": edges, **({"frames": frames} if frames else {})}


def _check_language(language: str) -> None:
    if language not in LANGUAGES:
        raise RequestError(f"Unknown language: {language}")


CALLS: dict[str, Callable[..., dict[str, Any]]] = {
    "write": write,
    "read": read,
    "rename": rename,
    "restyle": restyle,
    "turn": turn,
    "remove": remove,
    "recall": recall,
    "check": check,
}
