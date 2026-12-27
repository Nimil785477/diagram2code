# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""The flow behind both the diagram and the code.

A flow is plain JSON so the same functions can serve a local server, a hosted page or a browser
extension:

    {"nodes": [{"id": "check", "label": "Check stock", "bbox": [x, y, w, h], "line": 4}],
     "edges": [{"from": "check", "to": "ship", "label": "yes"}]}

A node id is also the name of its function in the code. Everything else is optional:

    node: shape, fill, stroke, text      edge: kind, path, dashed, stroke, line
    flow: look, with the page, fill, stroke, text and arrow colour of the whole chart

Without a shape, a step with several ways out is a decision and any other one a process.
"""

from __future__ import annotations

import keyword
import re
from collections import Counter
from typing import Any

Flow = dict[str, Any]

GAP = 56


class CodeError(ValueError):
    """The code does not describe a flow yet. `line` is where to look."""

    def __init__(self, message: str, line: int) -> None:
        super().__init__(message)
        self.line = line


_RESERVED = {
    "run",
    "main",
    "ctx",
    "START",
    "end",  # breaks Mermaid
    # JavaScript words that Python would allow as names
    *(
        "break case catch const continue debugger default delete do else enum export extends"
    ).split(),
    *("false finally for function if import in instanceof let new null return static").split(),
    *("super switch this throw true try typeof undefined var void while with yield").split(),
}


def to_name(label: str, taken: set[str] | None = None, fallback: str = "step") -> str:
    """A function name for a label, valid in every supported language and unique."""
    name = (
        re.sub(r"[^0-9a-zA-Z]+", "_", re.sub(r"['\u2019]", "", label)).strip("_").lower()
        or fallback
    )
    if name[0].isdigit():
        name = f"{fallback}_{name}"
    if keyword.iskeyword(name) or name in _RESERVED:
        name += "_step"
    taken = taken or set()
    unique, count = name, 2
    while unique in taken:
        unique, count = f"{name}_{count}", count + 1
    return unique


def to_label(name: str) -> str:
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ").strip()
    return words[:1].upper() + words[1:] or name


def starts(flow: Flow) -> list[str]:
    """Steps nothing leads to. A flow that is one big loop starts at its first step."""
    targets = {edge["to"] for edge in flow["edges"] if edge["from"] != edge["to"]}
    ids = [node["id"] for node in flow["nodes"]]
    reached = [i for i in ids if i not in targets]
    seen = set(reached)
    queue = list(reached)
    while True:
        while queue:
            current = queue.pop()
            for edge in flow["edges"]:
                if edge["from"] == current and edge["to"] not in seen:
                    seen.add(edge["to"])
                    queue.append(edge["to"])
        rest = [i for i in ids if i not in seen]
        if not rest:
            return [i for i in ids if i in set(reached)]
        reached.append(rest[0])  # a loop that nothing leads into
        seen.add(rest[0])
        queue.append(rest[0])


def reading_order(flow: Flow) -> list[str]:
    """Steps in the order a person would follow them."""
    order: list[str] = []
    queue = starts(flow)
    while queue:
        current = queue.pop(0)
        if current in order:
            continue
        order.append(current)
        queue += [e["to"] for e in flow["edges"] if e["from"] == current and e["to"] not in order]
    return order


def from_detection(
    nodes: list[Any],
    edges: list[tuple[int, int]],
    labels: dict[int, str],
    edge_labels: dict[tuple[int, int], str] | None = None,
    *,
    looks: dict[int, dict[str, str]] | None = None,
    routes: dict[tuple[int, int], dict[str, Any]] | None = None,
    page: dict[str, str] | None = None,
) -> Flow:
    """Name and order the steps found in an image."""
    raw: Flow = {
        "nodes": [{"id": n.id, "bbox": [int(v) for v in n.bbox]} for n in nodes],
        "edges": [{"from": int(a), "to": int(b)} for a, b in edges],
    }
    raw["nodes"].sort(key=lambda n: (n["bbox"][1] + n["bbox"][0], n["bbox"][0]))
    names: dict[int, tuple[str, str]] = {}
    for position, node_id in enumerate(reading_order(raw), start=1):
        label = " ".join(labels.get(node_id, "").split()) or f"Step {position}"
        taken = {name for name, _ in names.values()}
        names[node_id] = (to_name(label, taken), label)

    def why(edge: dict[str, int]) -> str:
        return " ".join((edge_labels or {}).get((edge["from"], edge["to"]), "").split())

    boxes = {n["id"]: n["bbox"] for n in raw["nodes"]}
    found = [
        {"id": name, "label": label, "bbox": boxes[node_id], **(looks or {}).get(node_id, {})}
        for node_id, (name, label) in names.items()
    ]
    arrows = [
        {
            "from": names[e["from"]][0],
            "to": names[e["to"]][0],
            "label": why(e),
            **(routes or {}).get((e["from"], e["to"]), {}),
        }
        for e in raw["edges"]
    ]
    look = dict(page or {})
    plain = {"fill": "white", "stroke": "black", "text": "black"}
    for key, usual in plain.items():
        _share(found, key, look, key, usual)
    _share(arrows, "stroke", look, "arrow", "black")
    return {"nodes": found, "edges": arrows, **({"look": look} if look else {})}


def _share(items: list[dict], key: str, look: dict[str, str], name: str, usual: str) -> None:
    """Say a colour that most of the chart has once, for the whole chart."""
    values = Counter(item[key] for item in items if key in item)
    if not values:
        return
    value, count = values.most_common(1)[0]
    if count < 2 or count < 0.7 * len(items):
        return
    look[name] = value
    for item in items:
        if item.get(key) == value:
            del item[key]
        else:
            item.setdefault(key, usual)


def place(flow: Flow, previous: Flow | None) -> Flow:
    """Keep every step where it was, and find room for new ones next to the step before them."""
    old = {node["id"]: node["bbox"] for node in (previous or {}).get("nodes", [])}
    nodes = flow["nodes"]
    placed = {node["id"]: list(old[node["id"]]) for node in nodes if node["id"] in old}

    # A renamed step disappears under one name and appears under another, in the same place.
    gone = [i for i in old if i not in {node["id"] for node in nodes}]
    fresh = [node["id"] for node in nodes if node["id"] not in old]
    renamed = dict(zip(gone, fresh, strict=True)) if len(gone) == len(fresh) else {}
    placed.update({new: list(old[was]) for was, new in renamed.items()})
    _keep_routes(flow, previous, renamed)

    boxes = list(placed.values()) or [[0, 0, 130, 58]]
    width = sorted(b[2] for b in boxes)[len(boxes) // 2]
    height = sorted(b[3] for b in boxes)[len(boxes) // 2]

    def is_free(box: list[int]) -> bool:
        return all(
            box[0] + box[2] + 16 <= b[0]
            or b[0] + b[2] + 16 <= box[0]
            or box[1] + box[3] + 16 <= b[1]
            or b[1] + b[3] + 16 <= box[1]
            for b in placed.values()
        )

    order = reading_order(flow)
    for node_id in order:
        if node_id in placed:
            continue
        before = [e["from"] for e in flow["edges"] if e["to"] == node_id and e["from"] in placed]
        if before:
            x, y, w, h = placed[before[0]]
            across = runs_across(flow, placed)
            spots = [
                (x + w + GAP + step * (width + GAP), y + shift * (height + GAP))
                if across
                else (x + shift * (width + GAP), y + h + GAP + step * (height + GAP))
                for step in range(8)
                for shift in (0, 1, -1, 2, -2)
            ]
        else:
            bottom = max((b[1] + b[3] for b in placed.values()), default=-GAP)
            left = min((b[0] for b in placed.values()), default=0)
            spots = [(left, bottom + GAP)]
        free = [[sx, sy, width, height] for sx, sy in spots if is_free([sx, sy, width, height])]
        placed[node_id] = free[0] if free else [spots[0][0], spots[0][1], width, height]

    for node in nodes:
        node["bbox"] = placed[node["id"]]
    return flow


def _keep_routes(flow: Flow, previous: Flow | None, renamed: dict[str, str]) -> None:
    """An arrow that still joins the same steps keeps its way through the picture."""
    ways = {
        (renamed.get(e["from"], e["from"]), renamed.get(e["to"], e["to"])): e
        for e in (previous or {}).get("edges", [])
        if e.get("path")
    }
    for edge in flow["edges"]:
        was = ways.get((edge["from"], edge["to"]))
        if was and was.get("kind", "straight") == edge.get("kind", "straight"):
            edge["path"] = was["path"]


def runs_across(flow: Flow, placed: dict[str, list[int]]) -> bool:
    """True if the diagram mostly flows sideways, or says so before anything is placed."""
    across = down = 0
    for edge in flow["edges"]:
        a, b = placed.get(edge["from"]), placed.get(edge["to"])
        if a and b:
            across += abs(a[0] + a[2] / 2 - b[0] - b[2] / 2)
            down += abs(a[1] + a[3] / 2 - b[1] - b[3] / 2)
    return across > down if across or down else bool(flow.get("across"))
