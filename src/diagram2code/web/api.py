# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""What the web app can ask for. Plain data in, plain data out."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from diagram2code.schema import Node
from diagram2code.vision.detect_edges import detect_edges
from diagram2code.vision.detect_nodes import detect_nodes
from diagram2code.vision.extract_labels import extract_edge_labels, extract_node_labels
from diagram2code.vision.preprocess import flatten_to_bgr, is_paper, to_gray
from diagram2code.vision.read_colors import line_colors, read_colors
from diagram2code.vision.read_context import Context, read_context
from diagram2code.vision.shape_model import read_shapes
from diagram2code.vision.trace_arrows import trace_arrows

from .flow import Flow, from_detection, place, to_name
from .look import KINDS, NODE_COLORS, SHAPES, check_color, read_node, write_arrow, write_node
from .mermaid import rename_mermaid, restyle_mermaid
from .read_code import CodeError, read_code
from .write_code import LANGUAGES, write_code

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
    gray = to_gray(bgr)
    nodes = detect_nodes(gray)
    if not nodes:
        raise RequestError("No boxes found. Use a picture where each step has a clear outline.")
    edges = detect_edges(gray, nodes)
    context = read_context(gray, {node.id: node.bbox for node in nodes}, edges)
    if context.extra:
        nodes = [node for node in nodes if node.id not in context.extra]
        edges = [edge for edge in edges if not set(edge) & context.extra]
    skipped = {frozenset(pair) for pair in context.skips}
    edges = [edge for edge in edges if frozenset(edge) not in skipped]
    routes = trace_arrows(gray, nodes, edges)
    paths = {edge: route["path"] for edge, route in routes.items()}
    trails = {edge: route.pop("trail") for edge, route in routes.items()}
    places: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    texts = extract_edge_labels(gray, nodes, edges, trails, places)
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
    looks = {
        node.id: {"shape": shape, **look}
        for node, shape, look in zip(nodes, read_shapes(gray, boxes), colors, strict=True)
    }
    letters = {i for i, look in looks.items() if look["shape"] in ("circle", "offpage", "dot")}
    labels = _labels(bgr, nodes, letters)
    for i, look in looks.items():  # a dark circle with a letter in it is not a junction
        if look["shape"] == "dot" and re.fullmatch(r"[A-Z0-9]{1,2}", labels.get(i, "")):
            look["shape"] = "circle"
        elif look["shape"] == "dot":
            labels.pop(i, None)
    routes |= {pair: {"omitted": True} for pair in context.skips}
    continued = _continued(looks, edges, labels)
    routes |= {pair: {"continued": True} for pair in continued}
    for node in nodes:
        look = looks[node.id]
        if look["shape"] in ("bar", "dot"):  # solid, so its inside is what is drawn
            look["stroke"] = look.pop("fill", look.get("stroke", "black"))
    nodes = [
        Node(node.id, _with_tail(node.bbox)) if looks[node.id]["shape"] == "reel" else node
        for node in nodes
    ]
    height, width = gray.shape
    return {
        "flow": from_detection(
            nodes,
            [*edges, *context.skips, *continued],
            labels,
            texts,
            looks=looks,
            routes=routes,
            page=page,
            notes=context.notes,
            frames=_frames(context),
        ),
        "size": [int(width), int(height)],
    }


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

    Both have the same letter. Without readable letters, there must be only one such pair.
    """
    sources, targets = {a for a, _ in edges}, {b for _, b in edges}
    pairs = []
    for shape in ("circle", "offpage"):
        marks = [i for i, look in looks.items() if look["shape"] == shape]
        ends = [i for i in marks if i in targets and i not in sources]
        begins = [i for i in marks if i in sources and i not in targets]
        if len(ends) == len(begins) == 1:
            first, second = labels.get(ends[0], ""), labels.get(begins[0], "")
            if not first or not second or first.lower() == second.lower():
                pairs.append((ends[0], begins[0]))
            continue
        for i in ends:
            same = [k for k in begins if labels.get(i) and labels.get(k) == labels[i]]
            if len(same) == 1:
                pairs.append((i, same[0]))
    return pairs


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
    words = [w for w in text.split() if any(c.isalnum() for c in w)]
    if len(words) > 1 and len(words[0]) == 1 and words[0].islower():
        words = words[1:]
    label = " ".join(words).strip("|<>_-—~=*'\"`“”‘’.,:;/\\ ")
    letters = sum(c.isalnum() for c in label)
    return label if letters >= 3 and letters >= 0.6 * len(label.replace(" ", "")) else ""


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
    "check": check,
}
