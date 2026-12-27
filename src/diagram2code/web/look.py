# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""How a chart looks, written in code.

Python and JavaScript have no words for shapes and colours, so they are kept in comments that do
not change what the program does:

    # @chart page=#fffdf5 arrow=#555555      the whole chart
    # @data fill=#dae8fc stroke=#6c8ebf      above a step
    return pack  # yes @curved @dashed stroke=#b85450      an arrow and its text
    # @note Count it twice                   above a step, a remark beside it
    # @group Billing: check, pay             steps in a frame. @lane is the same for a lane
    # @key Dashed means optional             the legend

Mermaid has shapes and colours of its own. See mermaid.py.
"""

from __future__ import annotations

import re

from .flow import FRAMES, CodeError, Flow

SHAPES = (
    "process round terminator oval circle stop decision data subroutine preparation manual "
    "trapezoid input display document documents database disk store memory delay card tape flag "
    "sort collate merge extract offline transfer reel offpage sum or loop_start loop_end bar "
    "parallel dot"
).split()
KINDS = ("straight", "elbow", "curved", "zigzag")
MARKS = ("dashed", "jump", "omitted", "continued")  # what else an arrow can be
NODE_COLORS = ("fill", "stroke", "text")
CHART_COLORS = ("page", "fill", "stroke", "text", "arrow")

_COLOR = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})|[a-zA-Z]{3,20}")
_WORD = re.compile(r"(?:^|(?<=\s))@([a-zA-Z][\w-]*)")
_PAIR = re.compile(r"(?:^|(?<=\s))([a-z]+)=(\S+)")

Look = dict[str, str | bool]


def check_color(value: str, line: int) -> str:
    if not _COLOR.fullmatch(value):
        message = f"This is not a colour: {value[:20]}. Use one such as #dae8fc or lightblue."
        raise CodeError(message, line)
    return value.lower()


def _colors(text: str, allowed: tuple[str, ...], line: int) -> Look:
    return {k: check_color(v, line) for k, v in _PAIR.findall(text) if k in allowed}


def read_node(text: str, line: int) -> Look | None:
    """The look in a comment above a step, or None if it is an ordinary comment."""
    word = _WORD.match(text.strip())
    if not word:
        return None
    name = word[1].lower().replace("-", "_")
    look = _colors(text, NODE_COLORS, line)
    if name in SHAPES:
        look["shape"] = name
    elif name in ("chart", "note", *FRAMES) or name != "look" and not look:
        return None  # the whole chart, or a remark such as @todo
    elif name != "look":
        raise CodeError(f"Unknown shape: @{word[1]}. Try @process, @decision or @data.", line)
    return look


def read_note(text: str) -> str:
    """The remark in a comment above a step, or nothing."""
    found = re.match(r"\s*@note\s+(\S.*)", text)
    return " ".join(found[1].split()) if found else ""


def read_frame(text: str) -> dict | None:
    """A group, a lane or a legend from a comment about the whole chart."""
    found = re.match(r"\s*@(\w+)\b[ \t]*(.*)", text)
    if not found or found[1] not in FRAMES:
        return None
    if found[1] == "key":
        return {"kind": "key", "label": found[2].strip(), "steps": []}
    label, colon, names = found[2].rpartition(":")
    steps = re.findall(r"\w+", names) if colon else []
    return {"kind": found[1], "label": label.strip(), "steps": steps} if steps else None


def write_frames(flow: Flow) -> list[str]:
    """One comment for every group, lane and legend."""
    lines = []
    for frame in flow.get("frames") or []:
        label = " ".join((frame.get("label") or "").split()).replace("@", "")
        if frame["kind"] == "key":
            lines.append(f"@key {label}".strip())
        elif frame["steps"]:
            lines.append(f"@{frame['kind']} {label}: {', '.join(frame['steps'])}")
    return lines


def write_note(node: dict) -> str:
    text = " ".join((node.get("note") or "").replace("*/", "").split())
    return f"@note {text}" if text else ""


def read_chart(text: str, line: int) -> Look | None:
    text = text.strip()
    return _colors(text, CHART_COLORS, line) if re.match(r"@chart\b", text) else None


def read_arrow(text: str, line: int) -> tuple[str, Look]:
    """(text beside the arrow, its look) from a comment after a return."""
    look: Look = {}
    first = len(text)
    for word in _WORD.finditer(text):
        name = word[1].lower()
        if name in KINDS:
            look["kind"] = name
        elif name in MARKS:
            look[name] = True
        elif name != "arrow":
            continue
        first = min(first, word.start())
    if first < len(text):
        look.update(_colors(text[first:], ("stroke",), line))
    if look.get("kind") == "straight":
        del look["kind"]
    return text[:first].strip(), look


def write_node(node: dict, is_choice: bool) -> str:
    """Comment for a step, or nothing if it looks as usual."""
    usual = "decision" if is_choice else "process"
    shape = node.get("shape") or usual
    colors = [f"{key}={node[key]}" for key in NODE_COLORS if node.get(key)]
    if shape == usual and not colors:
        return ""
    return " ".join([f"@{'look' if shape == usual else shape.replace('_', '-')}", *colors])


def write_arrow(edge: dict) -> str:
    """Text and look of an arrow, as they follow a return."""
    words = [f"@{edge['kind']}"] if edge.get("kind") in KINDS[1:] else []
    words += [f"@{mark}" for mark in MARKS if edge.get(mark)]
    if edge.get("stroke"):
        words = [*(words or ["@arrow"]), f"stroke={edge['stroke']}"]
    return " ".join([*(edge.get("label") or "").split(), *words])


def write_chart(flow: Flow) -> str:
    look = flow.get("look") or {}
    colors = [f"{key}={look[key]}" for key in CHART_COLORS if look.get(key)]
    return " ".join(["@chart", *colors]) if colors else ""
