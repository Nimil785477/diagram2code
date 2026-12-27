# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""What the web app can ask for. Plain data in, plain data out."""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

from diagram2code.schema import Node
from diagram2code.vision.detect_edges import detect_edges
from diagram2code.vision.detect_nodes import detect_nodes
from diagram2code.vision.extract_labels import extract_edge_labels, extract_node_labels
from diagram2code.vision.preprocess import dark_on_light, flatten_to_bgr
from diagram2code.vision.read_colors import line_colors, read_colors
from diagram2code.vision.shape_model import read_shapes
from diagram2code.vision.trace_arrows import trace_arrows

from .flow import Flow, from_detection, place, to_name
from .look import KINDS, NODE_COLORS, SHAPES, check_color, read_node, write_arrow, write_node
from .mermaid import rename_mermaid, restyle_mermaid
from .read_code import CodeError, read_code
from .write_code import LANGUAGES, write_code


class RequestError(ValueError):
    """Something the person can fix, in words meant for them."""


def detect(image: bytes) -> dict[str, Any]:
    """Read the flow in an image."""
    raw = np.frombuffer(image, dtype=np.uint8)
    decoded = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    if decoded is None:
        raise RequestError("This file is not an image that can be read. Try a PNG or JPEG.")
    bgr = flatten_to_bgr(decoded)
    gray = dark_on_light(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    nodes = detect_nodes(gray)
    if not nodes:
        raise RequestError("No boxes found. Use a picture where each step has a clear outline.")
    edges = detect_edges(gray, nodes)
    routes = trace_arrows(gray, nodes, edges)
    paths = {edge: route["path"] for edge, route in routes.items()}
    trails = {edge: route.pop("trail") for edge, route in routes.items()}
    texts = extract_edge_labels(gray, nodes, edges, trails)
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
    height, width = gray.shape
    return {
        "flow": from_detection(
            nodes, edges, _labels(bgr, nodes), texts, looks=looks, routes=routes, page=page
        ),
        "size": [int(width), int(height)],
    }


def _along(path: list) -> np.ndarray:
    """Points spread over a path, away from its ends."""
    points = np.array(path, float)
    steps = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0.15, 0.7, 12) * steps[-1]
    return np.stack([np.interp(at, steps, points[:, k]) for k in (0, 1)], axis=1)


def _labels(bgr: np.ndarray, nodes: list[Node]) -> dict[int, str]:
    """Text in the boxes, if the optional OCR extra is installed."""
    found = {key: _clean(text) for key, text in extract_node_labels(bgr, nodes).items()}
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
    try:
        return {"flow": place(read_code(code, language), previous)}
    except CodeError as error:
        return {"problem": {"message": str(error), "line": error.line}}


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
    if language == "mermaid":
        changed = restyle_mermaid(code, target, item)
    elif is_step:
        exits = sum(edge["from"] == target for edge in flow["edges"])
        changed = _with_look(code, language, item["line"], write_node(item, exits > 1))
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
    found = re.match(
        rf"(.*\breturn\b.*?\b{re.escape(target)}\b[^#\n]*?)\s*(?:{sign}.*)?$", lines[line - 1]
    )
    if not found:
        raise RequestError("Change this arrow in the code. Its line has more than one step in it.")
    lines[line - 1] = f"{found[1]}{'  #' if sign == '#' else ' //'} {note}" if note else found[1]
    return "\n".join(lines)


def _moved(flow: Flow, node_id: str, name: str) -> Flow:
    nodes = [{**n, "id": name} if n["id"] == node_id else n for n in flow["nodes"]]
    edges = [{**e, **{k: name for k in ("from", "to") if e[k] == node_id}} for e in flow["edges"]]
    return {**flow, "nodes": nodes, "edges": edges}


def _check_language(language: str) -> None:
    if language not in LANGUAGES:
        raise RequestError(f"Unknown language: {language}")
