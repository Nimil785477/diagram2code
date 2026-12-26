"""What the web app can ask for. Plain data in, plain data out."""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

from diagram2code.schema import Node
from diagram2code.vision.detect_edges import detect_edges
from diagram2code.vision.detect_shapes import detect_rectangles
from diagram2code.vision.extract_labels import extract_node_labels
from diagram2code.vision.preprocess import flatten_to_bgr, preprocess_bgr_to_bin

from .flow import Flow, from_detection, place, to_name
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
    gray, binary = preprocess_bgr_to_bin(bgr)
    nodes = detect_rectangles(binary)
    if not nodes:
        raise RequestError("No boxes found. Use a picture where each step has a clear outline.")
    edges = detect_edges(gray, nodes)
    height, width = gray.shape
    return {
        "flow": from_detection(nodes, edges, _labels(bgr, nodes)),
        "size": [int(width), int(height)],
    }


def _labels(bgr: np.ndarray, nodes: list[Node]) -> dict[int, str]:
    """Text in the boxes, if the optional OCR extra is installed."""
    # Read inside the outline, or its strokes come back as letters. Small text reads better big.
    zoom = 3
    big = cv2.resize(bgr, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    inner = []
    for node in nodes:
        x, y, w, h = node.bbox
        margin = 5 if _is_pointed(bgr, node.bbox) else 12
        dx, dy = max(4, w // margin), max(4, h // margin)
        box = (x + dx, y + dy, w - 2 * dx, h - 2 * dy)
        inner.append(Node(node.id, tuple(int(v * zoom) for v in box)))
    found = {key: _clean(text) for key, text in extract_node_labels(big, inner).items()}
    return {key: text for key, text in found.items() if text}


def _is_pointed(bgr: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    """True for a diamond: half way along its slanted sides there is a stroke."""
    x, y, w, h = box
    dark = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < 128
    spots = [(x + w * i // 4, y + h * j // 4) for i in (1, 3) for j in (1, 3)]
    return all(dark[max(b - 3, 0) : b + 4, max(a - 3, 0) : a + 4].any() for a, b in spots)


def _clean(text: str) -> str:
    """Drop what is not a label: stray marks, and strokes read as a letter or two."""
    words = [w for w in text.split() if any(c.isalnum() for c in w)]
    if len(words) > 1 and len(words[0]) == 1 and words[0].islower():
        words = words[1:]
    label = " ".join(words).strip("|<>_-—~=*'\"`.,:;/\\ ")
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

    moved = {
        **previous,
        "nodes": [{**n, "id": name} if n["id"] == node_id else n for n in previous["nodes"]],
    }
    return {"code": renamed, **read(renamed, language, moved)}


def _check_language(language: str) -> None:
    if language not in LANGUAGES:
        raise RequestError(f"Unknown language: {language}")
