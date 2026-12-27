# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""The flow behind both the diagram and the code.

A flow is plain JSON so the same functions can serve a local server, a hosted page or a browser
extension:

    {"nodes": [{"id": "check", "label": "Check stock", "bbox": [x, y, w, h], "line": 4}],
     "edges": [{"from": "check", "to": "ship", "label": "yes"}]}

A node id is also the name of its function in the code. Everything else is optional:

    node: shape, fill, stroke, text, note, every
    edge: kind, path, at (the middle of its text), dashed, jump, omitted, continued, stroke, line
    flow: look, with the page, fill, stroke, text and arrow colour of the whole chart
          frames, with the kind, label, steps and bbox of groups, lanes and legends

Without a shape, a step with several ways out is a decision and any other one a process. A step
with `every` goes on along all of its ways out, not along one of them.
"""

from __future__ import annotations

import keyword
import re
from collections import Counter
from typing import Any

Flow = dict[str, Any]

GAP = 56
FRAMES = ("group", "lane", "key")
BARS = ("bar", "parallel")  # they start all branches, and wait for all of them
_ONE_WAY = {"decision", "loop_start", "loop_end"}  # shapes that ask which way to go
_FRAME_ROOM = 24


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
    "WAIT",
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


def mark_forks(flow: Flow) -> Flow:
    """
    Find the steps that start several branches at once.

    These are bars, and other steps that are not decisions and have no text on their ways out.
    """
    for node in flow["nodes"]:
        ways = [edge for edge in flow["edges"] if edge["from"] == node["id"]]
        shape = node.get("shape")
        asks = shape is None or shape in _ONE_WAY or any(edge.get("label") for edge in ways)
        if len(ways) > 1 and (shape in BARS or not asks):
            node["every"] = True
        else:
            node.pop("every", None)
    return flow


def joins(flow: Flow) -> dict[str, int]:
    """{step: arrows that must arrive before it goes on}, for bars that end branches."""
    bars = [node["id"] for node in flow["nodes"] if node.get("shape") in BARS]
    waits = {i: sum(edge["to"] == i for edge in flow["edges"]) for i in bars}
    return {i: count for i, count in waits.items() if count > 1}


def _unnamed(shape: str | None, position: int, into: int, out: int) -> str:
    """A label for a symbol without text in it."""
    if shape in BARS:
        return "Join" if into > 1 and out <= 1 else "Fork"
    return "Junction" if shape == "dot" else f"Step {position}"


def from_detection(
    nodes: list[Any],
    edges: list[tuple[int, int]],
    labels: dict[int, str],
    edge_labels: dict[tuple[int, int], str] | None = None,
    *,
    looks: dict[int, dict[str, str]] | None = None,
    routes: dict[tuple[int, int], dict[str, Any]] | None = None,
    page: dict[str, str] | None = None,
    notes: dict[int, str] | None = None,
    frames: list[dict[str, Any]] | None = None,
) -> Flow:
    """Name and order the steps found in an image."""
    raw: Flow = {
        "nodes": [{"id": n.id, "bbox": [int(v) for v in n.bbox]} for n in nodes],
        "edges": [{"from": int(a), "to": int(b)} for a, b in edges],
    }
    raw["nodes"].sort(key=lambda n: (n["bbox"][1] + n["bbox"][0], n["bbox"][0]))
    names: dict[int, tuple[str, str]] = {}
    for position, node_id in enumerate(reading_order(raw), start=1):
        label = " ".join(labels.get(node_id, "").split()) or _unnamed(
            (looks or {}).get(node_id, {}).get("shape"),
            position,
            sum(e["to"] == node_id for e in raw["edges"]),
            sum(e["from"] == node_id for e in raw["edges"]),
        )
        taken = {name for name, _ in names.values()}
        names[node_id] = (to_name(label, taken), label)

    def why(edge: dict[str, int]) -> str:
        return " ".join((edge_labels or {}).get((edge["from"], edge["to"]), "").split())

    boxes = {n["id"]: n["bbox"] for n in raw["nodes"]}
    found = [
        {
            "id": name,
            "label": label,
            "bbox": boxes[node_id],
            **(looks or {}).get(node_id, {}),
            **({"note": notes[node_id]} if (notes or {}).get(node_id) else {}),
        }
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
    around = [
        {**frame, "steps": [names[i][0] for i in frame["steps"] if i in names]}
        for frame in frames or []
    ]
    flow = {"nodes": found, "edges": arrows, **({"look": look} if look else {})}
    return mark_forks({**flow, **({"frames": around} if around else {})})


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
        elif "path" in item or "bbox" in item:  # an arrow that was not followed has no colour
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

    if fresh and not renamed:
        _part_lanes(flow, placed)
    for node in nodes:
        node["bbox"] = placed[node["id"]]
    _place_frames(flow, previous, renamed, moved=bool(fresh and not renamed))
    return flow


def _around(boxes: list[list[int]], room: int) -> list[int]:
    left, top = min(b[0] for b in boxes) - room, min(b[1] for b in boxes) - room
    right = max(b[0] + b[2] for b in boxes) + room
    return [left, top, right - left, max(b[1] + b[3] for b in boxes) + room - top]


def _part_lanes(flow: Flow, placed: dict[str, list[int]]) -> None:
    """Move the steps of lanes that lie over each other apart, sideways."""
    lanes = [f for f in flow.get("frames", []) if f["kind"] == "lane" and f["steps"]]
    end = None
    for lane in lanes:
        steps = [placed[i] for i in lane["steps"] if i in placed]
        if not steps:
            continue
        left, _, width, _ = _around(steps, _FRAME_ROOM)
        shift = max(end - left, 0) if end is not None else 0
        for box in steps:
            box[0] += shift
        end = left + shift + width


def _place_frames(
    flow: Flow, previous: Flow | None, renamed: dict[str, str], *, moved: bool
) -> None:
    """Give every group, lane and legend a box. One that has not changed keeps its place."""
    frames = flow.get("frames")
    if not frames:
        return
    ids = {node["id"]: node["bbox"] for node in flow["nodes"]}
    for frame in frames:
        frame["steps"] = [i for i in frame["steps"] if i in ids]
    frames[:] = [f for f in frames if f["steps"] or f["kind"] == "key"]
    old = {
        (f["kind"], tuple(sorted(renamed.get(i, i) for i in f["steps"]))): f["bbox"]
        for f in (previous or {}).get("frames", [])
        if f.get("bbox")
    }
    whole = _around(list(ids.values()), _FRAME_ROOM) if ids else [0, 0, 200, 100]
    lanes = [f for f in frames if f["kind"] == "lane"]
    for frame in frames:
        kept = old.get((frame["kind"], tuple(sorted(frame["steps"]))))
        if kept and not (moved and frame["kind"] != "key"):
            frame["bbox"] = list(kept)
        elif frame["kind"] == "key":
            frame["bbox"] = [whole[0] + whole[2] + 30, whole[1], 170, 74]
        else:
            frame["bbox"] = _around([ids[i] for i in frame["steps"]], _FRAME_ROOM)
    boxes = [f["bbox"] for f in lanes]
    if boxes and not all(tuple(b[1:4:2]) == tuple(boxes[0][1:4:2]) for b in boxes):
        level = all(tuple(b[0:3:2]) == tuple(boxes[0][0:3:2]) for b in boxes)
        if not level:  # lanes side by side are all as tall as the chart
            for box in boxes:
                box[1], box[3] = whole[1] - _FRAME_ROOM, whole[3] + _FRAME_ROOM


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
            if was.get("at") and edge.get("label"):
                edge["at"] = was["at"]


def runs_across(flow: Flow, placed: dict[str, list[int]]) -> bool:
    """True if the diagram mostly flows sideways, or says so before anything is placed."""
    across = down = 0
    for edge in flow["edges"]:
        a, b = placed.get(edge["from"]), placed.get(edge["to"])
        if a and b:
            across += abs(a[0] + a[2] / 2 - b[0] - b[2] / 2)
            down += abs(a[1] + a[3] / 2 - b[1] - b[3] / 2)
    return across > down if across or down else bool(flow.get("across"))
