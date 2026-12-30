# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Take a step, an arrow or a frame out of a flow, and out of code that a person has added to."""

from __future__ import annotations

import ast
import re

from .flow import CodeError, Flow, joins, starts
from .look import read_frame, read_node, write_node
from .read_code import js_step_ends, js_words

Target = str | list[str] | dict[str, int]  # a step, an arrow [from, to], or {"frame": position}


def without(flow: Flow, target: Target) -> tuple[Flow, list[str]]:
    """
    The flow without this part, and the two steps that a new arrow joins, if there is one.

    A step in the middle of a line leaves the line whole: a -> b -> c becomes a -> c.
    """
    nodes, edges = list(flow["nodes"]), list(flow["edges"])
    frames = list(flow.get("frames") or [])
    joined: list[str] = []
    if isinstance(target, dict):
        del frames[target["frame"]]
    elif isinstance(target, list):
        edges = [e for e in edges if [e["from"], e["to"]] != target]
    else:
        box = next(n["bbox"] for n in nodes if n["id"] == target)
        nodes = [n for n in nodes if n["id"] != target]
        into = [e for e in edges if e["to"] == target and e["from"] != target]
        out = [e for e in edges if e["from"] == target and e["to"] != target]
        ways = [[e["from"], e["to"]] for e in edges]
        if len(into) == len(out) == 1:
            ends = [into[0]["from"], out[0]["to"]]
            if ends[0] != ends[1] and ends not in ways:
                joined = ends
                edges[edges.index(into[0])] = _one_arrow(into[0], out[0], box)
        edges = [e for e in edges if target not in (e["from"], e["to"])]
        frames = [{**f, "steps": [i for i in f["steps"] if i != target]} for f in frames]
        frames = [f for f in frames if f["steps"] or f["kind"] == "key"]
    nodes = [dict(node) for node in nodes]
    for node in nodes:
        was, now = (sum(e["from"] == node["id"] for e in ways) for ways in (flow["edges"], edges))
        if now < 2 <= was and not node.pop("every", None):
            node.setdefault("shape", "decision")  # its ways out no longer say so
    left = {key: value for key, value in flow.items() if key != "frames"}
    left |= {"nodes": nodes, "edges": edges, **({"frames": frames} if frames else {})}
    return left, joined


def _one_arrow(first: dict, second: dict, box: list[int]) -> dict:
    """The two arrows of a step that is gone, as one that takes the same way."""
    arrow = {**first, "to": second["to"], "label": first.get("label") or second.get("label") or ""}
    for key in ("path", "at", "kind", "jump", "omitted", "continued"):
        arrow.pop(key, None)
    if first.get("omitted") or second.get("omitted"):
        arrow["omitted"] = True
    ways = [first.get("path"), second.get("path")]
    if all(ways):
        (ax, ay), (bx, by) = ways[0][-1], ways[1][0]
        x, y, w, h = box
        sideways = min(ax - x, x + w - ax) < min(ay - y, y + h - ay)  # it comes in from the side
        corner = [bx, ay] if sideways else [ax, by]
        arrow["path"] = [*ways[0], corner, *ways[1]]
        kinds = {edge.get("kind", "straight") for edge in (first, second)}
        kind = "curved" if kinds == {"curved"} else "elbow" if "elbow" in kinds else "straight"
        if kind != "straight":
            arrow["kind"] = kind
        texts = [edge["at"] for edge in (first, second) if edge.get("label") and edge.get("at")]
        if texts:
            arrow["at"] = texts[0]
    return arrow


def cut(code: str, language: str, target: Target, flow: Flow, left: Flow, to: str) -> str | None:
    """
    The code without this part and everything else as it was, or None if that is not clear.

    `to` is the step that now comes after the ones before `target`, or nothing.
    """
    if joins(flow) != joins(left):
        return None  # run() counts arrows, and those numbers would be wrong
    if isinstance(target, dict):
        return _without_frame(code, language, flow["frames"][target["frame"]])
    source, name = target if isinstance(target, list) else ("", target)
    blocks = _blocks(code, language)
    if name not in blocks or source and source not in blocks:
        return None
    nothing = "None" if language == "python" else "null"
    begin, end = blocks[name]
    first, last = blocks[source] if source else (0, len(code))
    for at in reversed(_uses(code, language, name)):
        if first <= at < last and (source or not begin <= at < end):
            code, moved = _without_use(code, at, name, to, nothing)
            if at < begin:
                begin, end = begin + moved, end + moved
    if not source:
        code = code[:begin].rstrip("\n") + "\n\n" + code[end:].lstrip("\n")
        if language == "python":
            before = r"\n{2,}(?=(?:#[^\n]*\n)*(?:@|def |async def |START|if __))"
            code = re.sub(before, "\n\n\n", code)
    if starts(flow) != starts(left):
        new = f"START = [{', '.join(starts(left))}]"
        code = re.sub(r"\bSTART = \[[^\]]*\]", new, code, count=1)
    try:
        return _keep_decisions(code, language, flow, left)
    except (SyntaxError, CodeError, KeyError):  # it was written in a way that is not known here
        return None


def _keep_decisions(code: str, language: str, flow: Flow, left: Flow) -> str:
    """Say in a comment which steps are still decisions, though they have only one way out now."""
    shapes = {node["id"]: node.get("shape") for node in flow["nodes"]}
    sign = "#" if language == "python" else "//"
    for node in left["nodes"]:
        if node.get("shape") != shapes[node["id"]]:
            begin, _ = _blocks(code, language)[node["id"]]
            first = code[begin : code.find("\n", begin)]
            if read_node(first[len(sign) :], 1) is not None and first.startswith(sign):
                code = code[:begin] + code[begin + len(first) + 1 :]
            code = f"{code[:begin]}{sign} {write_node(node, False)}\n{code[begin:]}"
    return code


def _uses(code: str, language: str, name: str) -> list[int]:
    """Where the name stands in the code. Not in comments and texts."""
    if language != "python":
        return [at for word, at in js_words(code) if word == name]
    begins = [0]
    for line in code.splitlines(keepends=True):
        begins.append(begins[-1] + len(line))
    lines = code.splitlines()
    return sorted(
        begins[item.lineno - 1] + len(lines[item.lineno - 1].encode()[: item.col_offset].decode())
        for item in ast.walk(ast.parse(code))
        if isinstance(item, ast.Name) and item.id == name
    )


def _without_use(code: str, at: int, name: str, to: str, nothing: str) -> tuple[str, int]:
    """The code with one use of a step gone, and how much longer it is."""
    before, after = code[:at], code[at + len(name) :]
    was = len(code)
    alone = re.match(r",?[ \t]*(?:(?:#|//)[^\n]*)?\n", after)
    line = before.rpartition("\n")[2]
    if to:
        code = before + to + after
    elif not line.strip() and alone:  # a line of its own in a list
        code = before[: len(before) - len(line)] + after[alone.end() :]
    elif item := re.match(r",[ \t]*", after):
        code = before + after[item.end() :]
    elif item := re.search(r",[ \t]*$", before):
        code = before[: item.start()] + after
    elif before.endswith("["):
        code = before + after
    else:
        rest = re.match(r"(;?)[ \t]*(?:(?:#|//)[^\n]*)?", after)
        code = before + nothing + (rest[1] + after[rest.end() :] if rest else after)
    return code, len(code) - was


def _blocks(code: str, language: str) -> dict[str, tuple[int, int]]:
    """Where every function begins, with the comments right above it, and where it ends."""
    if language != "python":
        return {name: (_above(code, a, "//"), b) for name, a, b in js_step_ends(code)}
    begins = [0]
    for line in code.splitlines(keepends=True):
        begins.append(begins[-1] + len(line))
    found = {}
    for item in ast.parse(code).body:
        if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
            first = min([item.lineno, *(d.lineno for d in item.decorator_list)])
            last = item.end_lineno or item.lineno
            found[item.name] = (_above(code, begins[first - 1], "#"), begins[last])
    return found


def _above(code: str, at: int, sign: str) -> int:
    """The start of the comments that stand right above a place."""
    at = code.rfind("\n", 0, at) + 1
    doc = re.search(r"/\*\*(?:(?!\*/).)*\*/[ \t]*\n$", code[:at], flags=re.S)
    at = doc.start() if doc else at
    while at > 0:
        line = code.rfind("\n", 0, at - 1) + 1
        if not code[line:at].startswith(sign):
            break
        at = line
    return at


def _without_frame(code: str, language: str, frame: dict) -> str | None:
    sign = "#" if language == "python" else "//"
    kept, isgone = [], False
    for line in code.split("\n"):
        found = read_frame(line[len(sign) :]) if line.startswith(sign) else None
        same = found and all(found[key] == frame[key] for key in ("kind", "label"))
        if same and not isgone and set(frame["steps"]) <= set(found["steps"]):
            isgone = True
        else:
            kept.append(line)
    return "\n".join(kept) if isgone else None
