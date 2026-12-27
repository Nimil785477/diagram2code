# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Mermaid flowcharts, as used in GitHub, GitLab and mermaid.live, to and from a flow.

Only the flowchart part of Mermaid is covered. Icons and borders are skipped. Shapes, colours,
curves, groups and notes use Mermaid's own words. What it has no word for, such as the colour of
the page, is kept in comments: `%% @chart page=#fffdf5`, `%% orders: @sort`, `%% billing: @lane`
and `%% link 3: @zigzag`.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

from .flow import CodeError, Flow, mark_forks, reading_order, runs_across, to_name
from .look import (
    CHART_COLORS,
    MARKS,
    NODE_COLORS,
    Look,
    check_color,
    read_arrow,
    read_chart,
    read_frame,
    read_node,
)

_KEYWORDS = {"end", "subgraph", "graph", "flowchart", "direction", "style", "class", "click"}
_KEYWORDS |= {"classdef", "linkstyle", "default"}

_HEADER = re.compile(r"(?:flowchart|graph)(?:-elk)?(?:[ \t]+(TB|TD|BT|RL|LR))?[ \t]*(?=;|$)")
_OTHER = re.compile(
    r"(?:\w*[dD]iagram(?:-v\d)?|gantt|pie|mindmap|timeline|journey|gitGraph|C4\w+|architecture\S*"
    r"|block\S*|quadrantChart|sankey\S*|xychart\S*|kanban|packet\S*|zenuml)\b"
)
_STYLED = re.compile(r"(classDef|class|style|linkStyle)[ \t]+([^\n]*)")
_SKIPPED = re.compile(r"(?:direction|click|accTitle|accDescr)\b")
_SUBGRAPH = re.compile(r"subgraph\b[ \t]*([^\n;]*)")
_SUBGRAPH_END = re.compile(r"end[ \t]*(?=[;\n]|%%|$)")
_ID = re.compile(r"\w+(?:[-.](?![-.>=])\w+)*")
_SHORT = re.compile(r"[A-Z]{1,2}\d{0,3}")  # A, B1: names nobody would give a function
_SHAPES = [  # longest opening first: opening, closings with the shape they make
    ("(((", {")))": "stop"}),
    ("((", {"))": "circle"}),
    ("([", {"])": "terminator"}),
    ("[[", {"]]": "subroutine"}),
    ("[(", {")]": "database"}),
    ("[/", {"/]": "data", "\\]": "trapezoid"}),
    ("[\\", {"\\]": "data", "/]": "manual"}),
    ("{{", {"}}": "preparation"}),
    ("[", {"]": "process"}),
    ("(", {")": "round"}),
    ("{", {"}": "decision"}),
    (">", {"]": "flag"}),
]
_BRACKETS = {
    "process": ("[", "]"),
    "round": ("(", ")"),
    "terminator": ("([", "])"),
    "circle": ("((", "))"),
    "stop": ("(((", ")))"),
    "decision": ("{", "}"),
    "data": ("[/", "/]"),
    "trapezoid": ("[/", "\\]"),
    "manual": ("[\\", "/]"),
    "subroutine": ("[[", "]]"),
    "preparation": ("{{", "}}"),
    "database": ("[(", ")]"),
    "flag": (">", "]"),
}
_NAMED = {  # shapes that only have a name, for @{ shape: ... }. Mermaid 11.3 and later
    "input": "sl-rect",
    "display": "curv-trap",
    "delay": "delay",
    "document": "doc",
    "documents": "docs",
    "disk": "das",
    "store": "bow-rect",
    "memory": "win-pane",
    "card": "notch-rect",
    "tape": "flag",
    "collate": "hourglass",
    "merge": "flip-tri",
    "extract": "tri",
    "sum": "cross-circ",
    "loop_start": "notch-pent",
    "bar": "fork",
    "dot": "f-circ",
}
# The closest one, for shapes that Mermaid does not have. A comment remembers the real one.
_CLOSEST = {"oval": "terminator", "sort": "decision", "or": "circle", "offpage": "process"}
_CLOSEST |= {"loop_end": "loop_start", "parallel": "bar", "offline": "merge"}
_CLOSEST |= {"reel": "circle", "transfer": "flag"}
_OTHER_NAMES = {
    **{word: "process" for word in ("rect", "rectangle", "proc", "process")},
    **{word: "round" for word in ("rounded", "event")},
    **{word: "terminator" for word in ("stadium", "terminal", "pill")},
    **{word: "subroutine" for word in ("fr-rect", "subprocess", "subproc", "subroutine")},
    **{word: "database" for word in ("cyl", "cylinder", "database", "db")},
    **{word: "circle" for word in ("circle", "circ", "sm-circ", "start", "small-circle")},
    **{word: "stop" for word in ("dbl-circ", "double-circle", "fr-circ", "stop", "framed-circle")},
    **{word: "decision" for word in ("diam", "diamond", "decision", "question")},
    **{word: "preparation" for word in ("hex", "hexagon", "prepare")},
    **{word: "data" for word in ("lean-r", "lean-right", "in-out", "lean-l", "lean-left")},
    **{word: "trapezoid" for word in ("trap-b", "trapezoid", "priority", "trapezoid-bottom")},
    **{word: "manual" for word in ("trap-t", "inv-trapezoid", "manual", "trapezoid-top")},
    **{word: "input" for word in ("manual-input", "sloped-rectangle")},
    **{word: "display" for word in ("curved-trapezoid", "display")},
    **{word: "delay" for word in ("half-rounded-rectangle",)},
    **{word: "document" for word in ("document",)},
    **{word: "documents" for word in ("documents", "st-doc", "stacked-document")},
    **{word: "disk" for word in ("h-cyl", "horizontal-cylinder", "lin-cyl", "disk")},
    **{word: "store" for word in ("bow-tie-rectangle", "stored-data")},
    **{word: "memory" for word in ("internal-storage", "window-pane")},
    **{word: "card" for word in ("card", "notched-rectangle")},
    **{word: "tape" for word in ("paper-tape",)},
    **{word: "collate" for word in ("collate",)},
    **{word: "merge" for word in ("manual-file", "flipped-triangle")},
    **{word: "extract" for word in ("extract", "triangle")},
    **{word: "sum" for word in ("summary", "crossed-circle")},
    **{word: "loop_start" for word in ("loop-limit", "notched-pentagon")},
    **{word: "bar" for word in ("join",)},
    **{word: "flag" for word in ("odd",)},
    **{word: "dot" for word in ("junction", "filled-circle")},
    **{word: "note" for word in ("comment", "brace", "brace-l", "brace-r", "braces")},
}
_BY_NAME = {**_OTHER_NAMES, **{name: shape for shape, name in _NAMED.items()}}
_CSS = {"fill": "fill", "stroke": "stroke", "color": "text"}
_CURVES = {"elbow": "step", "curved": "basis"}
_LINK = re.compile(r"(<|[xo](?=[-=]))?(?:-{2,}[>xo]|-{3,}|={2,}[>xo]|={3,}|-\.+-[>xo]?|(~{3,}))")
_TEXT_LINK = re.compile(
    r"(<|[xo](?=[-=]))?(?:--|==|-\.)[ \t]*(\"[^\"\n]*\"|[^\n]*?)[ \t]*"
    r"(?:-{2,}[->xo]|={2,}[=>xo]|\.+-[>xo]?)"
)
_LINK_LABEL = re.compile(r"[ \t]*\|([^|\n]*)\|")


@dataclass
class _Node:
    key: str
    line: int
    label: str = ""
    drawn: tuple[int, int] | None = None  # where the shape with the label is in the code
    uses: list[tuple[int, int]] = field(default_factory=list)  # where the key is
    shape: str = ""
    classes: list[str] = field(default_factory=list)


@dataclass
class _Edge:
    source: str
    target: str
    label: str
    line: int
    number: int  # among all links in the code, as linkStyle counts them
    span: tuple[int, int]  # the link and its label
    dashed: bool = False
    is_back: bool = False  # the way back of a link with two heads


class _Reader:
    def __init__(self, code: str) -> None:
        self.code = code
        self.nodes: dict[str, _Node] = {}
        self.edges: list[_Edge] = []
        self.links = 0
        self.direction = "TD"
        self.classes: dict[str, Look] = {}
        self.styles: dict[str, Look] = {}  # per key
        self.link_styles: dict[int | str, Look] = {}  # per number, or "default"
        self.remarks: dict[str, Look] = {}  # per key, from comments
        self.chart: Look = {}
        self.link_remarks: dict[int, Look] = {}  # per number, from comments
        self.frames: list[dict] = []  # subgraphs with the keys in them, and the legend
        self._open: list[dict] = []  # subgraphs that have not ended yet
        self._read()
        self.notes = self._take_notes()

    # Every method below takes a position in the code and works inside one line.

    def _line(self, at: int) -> int:
        return self.code.count("\n", 0, at) + 1

    def _blank(self, at: int) -> int:
        while at < len(self.code) and self.code[at] in " \t\r":
            at += 1
        return at

    def _ends(self, at: int) -> bool:
        return at >= len(self.code) or self.code[at] in "\n;" or self.code.startswith("%%", at)

    def _read(self) -> None:
        started = settings = False
        at = 0
        while at < len(self.code):
            stop = self.code.find("\n", at)
            stop = len(self.code) if stop < 0 else stop
            text = self.code[at:stop].strip()
            begin = self._blank(at)
            if settings or text == "---" and not started:  # settings between two --- lines
                settings = (text != "---") if settings else True
            elif text.startswith("%%"):
                self._remark(text[2:].strip(), self._line(begin))
            elif not text or text.startswith("```"):
                pass
            elif not started:
                started = True
                begin = self._header(begin, text)
                self._statements(begin, stop)
            else:
                self._statements(begin, stop)
            at = stop + 1
        if not started:
            raise CodeError("No steps yet. Start with: flowchart TD", 1)

    def _remark(self, text: str, line: int) -> None:
        self.chart.update(read_chart(text, line) or {})
        frame = read_frame(text)
        if frame and frame["kind"] == "key":
            self.frames.append(frame)
        link = re.match(r"link (\d+):\s*(@.*)", text)
        if link:
            self.link_remarks[int(link[1])] = read_arrow(link[2], line)[1]
            return
        named = re.match(r"(\S+):\s*(@.*)", text)
        if named and named[2].strip() == "@lane":
            for other in self.frames:
                if other.get("key") == named[1]:
                    other["kind"] = "lane"
        elif named:
            self.remarks[named[1]] = read_node(named[2], line) or {}

    def _take_notes(self) -> dict[str, str]:
        """{key: remark} from remarks that hang on a node, which are then no longer nodes."""
        remarks = {key for key, node in self.nodes.items() if node.shape == "note"}
        notes, kept = {}, []
        for edge in self.edges:
            for remark, key in ((edge.source, edge.target), (edge.target, edge.source)):
                if remark in remarks:
                    if key not in remarks:
                        notes[key] = self.nodes[remark].label
                    break
            else:
                kept.append(edge)
        if remarks and len(remarks) < len(self.nodes):
            self.edges = kept
            for key in remarks:
                del self.nodes[key]
            for frame in self.frames:
                frame["steps"] = [key for key in frame["steps"] if key not in remarks]
        return notes

    def _subgraph(self, title: str) -> None:
        """subgraph Billing · subgraph one [Billing] · subgraph "Our billing\""""
        title = title.partition("%%")[0].strip()
        named = re.fullmatch(r"([\w-]+)[ \t]*\[(.*)\]", title)
        key, label = (named[1], named[2]) if named else (title.strip('"'), title)
        frame = {"kind": "group", "key": key, "label": _plain(label), "steps": []}
        self._open.append(frame)
        self.frames.append(frame)

    def _styled(self, kind: str, rest: str, line: int) -> None:
        """classDef name fill:#fff · class A,B name · style A fill:#fff · linkStyle 0 stroke:red"""
        rest = rest.partition("%%")[0].strip().rstrip(";")
        names, _, rest = rest.partition(" ")
        if kind == "class":
            for key in names.split(","):
                self.nodes.setdefault(key, _Node(key, line)).classes.append(rest.strip())
            return
        look: Look = {}
        curve = re.match(r"\s*interpolate\s+(\w+)", rest)
        if curve:
            # Mermaid bends every arrow a little. Only a curve asked for by name counts.
            look["kind"] = {"linear": "straight"}.get(curve[1]) or (
                "elbow" if curve[1].startswith("step") else "curved"
            )
        for name, value in re.findall(r"([\w-]+)\s*:\s*([^,;]+)", rest):
            if name in _CSS and re.fullmatch(r"#?\w+", value.strip()):
                look[_CSS[name]] = check_color(value.strip(), line)
            elif name == "stroke-dasharray" and kind == "linkStyle":
                look["dashed"] = value.strip() != "0"
        for name in names.split(","):
            if kind == "linkStyle":
                number = int(name) if name.isdigit() else name
                self.link_styles.setdefault(number, {}).update(look)
            else:
                (self.classes if kind == "classDef" else self.styles).setdefault(name, {}).update(
                    look
                )

    def look_of(self, key: str) -> Look:
        """Shape and colours of a node. The most specific wins."""
        node, look = self.nodes[key], {}
        for name in node.classes:
            look.update(self.classes.get(name, {}))
        look.update(self.styles.get(key, {}))
        if node.shape:
            look["shape"] = node.shape
        look.update(self.remarks.get(key, {}))
        return look

    def look_of_edge(self, edge: _Edge) -> Look:
        look = {**self.link_styles.get(edge.number, {})}
        if edge.dashed:
            look["dashed"] = True
        usual = self.link_styles.get("default", {}).get("kind", "straight")
        look.setdefault("kind", usual)
        look.update(self.link_remarks.get(edge.number, {}))
        kept = {k: v for k, v in look.items() if k in ("kind", "stroke", *MARKS) and v}
        if kept["kind"] == "straight":
            del kept["kind"]
        return kept

    def look_of_chart(self) -> Look:
        look = {**self.classes.get("default", {}), **self.chart}
        arrow = self.link_styles.get("default", {}).get("stroke")
        return {**look, "arrow": arrow} if arrow else look

    def _header(self, at: int, text: str) -> int:
        header = _HEADER.match(text)
        if header:
            self.direction = header[1] or "TD"
            return at + header.end()
        other = _OTHER.match(text)
        if other:
            message = f"Only flowcharts can become steps, and this is a {other[0]}."
            raise CodeError(message, self._line(at))
        raise CodeError("A Mermaid flowchart starts with: flowchart TD", self._line(at))

    def _statements(self, at: int, stop: int) -> None:
        while at < stop:
            at = self._blank(at)
            if at < len(self.code) and self.code[at] == ";":
                at += 1
            elif self._ends(at):
                return
            elif self._is_node(at):
                at = self._chain(at)
            elif styled := _STYLED.match(self.code, at):
                self._styled(styled[1], styled[2], self._line(at))
                return
            elif opened := _SUBGRAPH.match(self.code, at):
                self._subgraph(opened[1])
                at = opened.end()
            elif self._open and (ended := _SUBGRAPH_END.match(self.code, at)):
                self._open.pop()
                at = ended.end()
            elif _SKIPPED.match(self.code, at) or _SUBGRAPH_END.match(self.code, at):
                return
            else:
                at = self._chain(at)

    def _is_node(self, at: int) -> bool:
        """Words such as class can also be the name of a node: class --> next."""
        word = _ID.match(self.code, at)
        after = self._blank(word.end()) if word else at
        return word is not None and word[0] != "end" and bool(_LINK.match(self.code, after))

    def _chain(self, at: int) -> int:
        group, at = self._group(at)
        while True:
            at = self._blank(at)
            if self._ends(at):
                return at
            link = _LINK.match(self.code, at)
            label, begin = "", at
            hidden = bool(link and link[2])
            if link:
                at = end = link.end()
                piped = _LINK_LABEL.match(self.code, at)
                if piped:
                    label, at = piped[1], piped.end()
                    end = at
            else:
                link = _TEXT_LINK.match(self.code, at)
                if not link:
                    raise self._unexpected(at)
                label, at = link[2], link.end()
                end = at
            at = self._blank(at)
            if self._ends(at):
                raise CodeError(
                    "This arrow leads nowhere. Add a step after it.", self._line(at - 1)
                )
            before = group
            group, at = self._group(at)
            dashed = re.match(r"[<xo]?-\.", self.code[begin:end]) is not None
            for a in before:
                for b in group:
                    edge = (_plain(label), self._line(begin), self.links, (begin, end), dashed)
                    self.links += 1
                    if not hidden:
                        self.edges.append(_Edge(a, b, *edge))
                        if link[1] == "<":
                            self.edges.append(_Edge(b, a, *edge, is_back=True))

    def _group(self, at: int) -> tuple[list[str], int]:
        key, at = self._node(at)
        group = [key]
        while True:
            after = self._blank(at)
            if not self.code.startswith("&", after):
                return group, at
            key, at = self._node(self._blank(after + 1))
            group.append(key)

    def _node(self, at: int) -> tuple[str, int]:
        name = _ID.match(self.code, at)
        if not name:
            raise self._unexpected(at)
        key, at = name[0], name.end()
        node = self.nodes.setdefault(key, _Node(key, self._line(name.start())))
        node.uses.append(name.span())
        for frame in self._open:
            if key not in frame["steps"]:
                frame["steps"].append(key)
        for opening, closings in _SHAPES:
            if self.code.startswith(opening, at):
                label, end = self._label(at + len(opening), opening, tuple(closings))
                node.label, node.drawn, node.line = label, (at, end), self._line(at)
                node.shape = next(v for k, v in closings.items() if self.code.endswith(k, at, end))
                at = end
                break
        else:
            if self.code.startswith("@{", at):
                end = self.code.find("}", at)
                if end < 0:
                    raise CodeError("This { is never closed.", self._line(at))
                label = re.search(r"label\s*:\s*(\"[^\"]*\"|'[^']*'|[^,}\n]+)", self.code[at:end])
                if label:
                    node.label, node.line = _plain(label[1]), self._line(at)
                named = re.search(r"shape\s*:\s*[\"']?([\w-]+)", self.code[at:end])
                if named:
                    node.shape = _BY_NAME.get(named[1], "process")
                if label or named:
                    node.drawn = (at, end + 1)
                at = end + 1
        style = re.compile(r":::([\w,-]+)").match(self.code, at)
        if style:
            node.classes += style[1].split(",")
        return key, style.end() if style else at

    def _label(self, at: int, opening: str, closings: tuple[str, ...]) -> tuple[str, int]:
        first = self._blank(at)
        search = at
        if self.code.startswith('"', first):
            quote = self.code.find('"', first + 1)
            if quote < 0:
                raise CodeError("This text is missing its closing quote.", self._line(first))
            search = quote + 1
        line_end = self.code.find("\n", search)
        line_end = len(self.code) if line_end < 0 else line_end
        ends = [(self.code.find(c, search, line_end), c) for c in closings]
        ends = [(place, c) for place, c in ends if place >= 0]
        if not ends:
            raise CodeError(f"This {opening} is never closed.", self._line(at))
        place, closing = min(ends)
        return _plain(self.code[at:place]), place + len(closing)

    def _unexpected(self, at: int) -> CodeError:
        rest = self.code[at:].partition("\n")[0].strip()
        return CodeError(f"Mermaid does not expect this here: {rest[:24]}", self._line(at))


def _plain(text: str) -> str:
    """A label without quotes, line breaks, icons and escapes."""
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    if len(text) > 1 and text[0] == text[-1] == "`":
        text = text[1:-1].strip()
    text = re.sub(r"<br\s*/?>|</?[a-zA-Z][^<>]*>", " ", text)
    text = re.sub(r"\bfa[bklrs]?:fa-[\w-]+", " ", text)
    text = re.sub(r"#(\d+);", r"&#\1;", text)
    text = re.sub(r"#([a-zA-Z]+);", r"&\1;", text)
    return " ".join(html.unescape(text).split())


def _escaped(text: str) -> str:
    swaps = {
        "#": "#35;",
        '"': "#quot;",
        "<": "#lt;",
        ">": "#gt;",
        "&": "#amp;",
        "|": "#124;",
        "`": "#96;",
    }
    return "".join(swaps.get(c, c) for c in " ".join(text.split()))


def _to_key(node_id: str) -> str:
    """Mermaid breaks on nodes called end, for example. An extra underscore keeps them apart."""
    return f"{node_id}_" if node_id.rstrip("_").lower() in _KEYWORDS else node_id


def _from_key(key: str) -> str:
    return key[:-1] if key.endswith("_") and key.rstrip("_").lower() in _KEYWORDS else key


def _ids(reader: _Reader) -> dict[str, str]:
    """The step name for every Mermaid key. A short key such as A gets a name from its label."""
    names = {k: _from_key(k) for k in reader.nodes if k.isidentifier() and not _SHORT.fullmatch(k)}
    taken = set(names.values())
    for key, node in reader.nodes.items():
        if key not in names:
            names[key] = to_name(node.label or key, taken)
            taken.add(names[key])
    return names


def read_mermaid(code: str) -> Flow:
    reader = _Reader(code)
    if not reader.nodes:
        raise CodeError("No steps yet. Add one, such as: A[Start]", 1)
    names = _ids(reader)
    edges: list[dict] = []
    for found in reader.edges:
        edge = {"from": names[found.source], "to": names[found.target], "label": found.label}
        if not any((e["from"], e["to"]) == (edge["from"], edge["to"]) for e in edges):
            edges.append({**edge, "line": found.line, **reader.look_of_edge(found)})
    nodes = [
        {
            "id": names[n.key],
            "key": n.key,
            "label": n.label or n.key,
            "line": n.line,
            **reader.look_of(n.key),
            **({"note": reader.notes[n.key]} if reader.notes.get(n.key) else {}),
        }
        for n in reader.nodes.values()
    ]
    look = reader.look_of_chart()
    flow = {"nodes": nodes, "edges": edges, "across": reader.direction in {"LR", "RL"}}
    # An arrow can also lead to a whole subgraph. Then its name is a node, not a frame.
    frames = [
        {
            "kind": frame["kind"],
            "label": frame["label"],
            "steps": [names[key] for key in frame["steps"] if key in names],
        }
        for frame in reader.frames
        if frame["kind"] == "key" or frame["steps"]
    ]
    flow |= {"look": look} if look else {}
    return mark_forks(flow | ({"frames": frames} if frames else {}))


def _css(look: Look, names: tuple[str, ...]) -> str:
    words = {ours: css for css, ours in _CSS.items()}
    return ",".join(f"{words[key]}:{look[key]}" for key in names if look.get(key))


def _drawn(shape: str, label: str) -> str:
    """The label in the brackets of its shape."""
    shape = _CLOSEST.get(shape, shape)
    if shape in _BRACKETS:
        left, right = _BRACKETS[shape]
        return f'{left}"{_escaped(label)}"{right}'
    return f'@{{ shape: {_NAMED[shape]}, label: "{_escaped(label)}" }}'


def write_mermaid(flow: Flow) -> str:
    nodes = {node["id"]: node for node in flow["nodes"]}
    keys = {i: node.get("key") or _to_key(i) for i, node in nodes.items()}
    if len(set(keys.values())) < len(keys):
        keys = {i: _to_key(i) for i in nodes}
    boxes = {i: node["bbox"] for i, node in nodes.items() if "bbox" in node}
    leaving = [edge["from"] for edge in flow["edges"]]
    look = flow.get("look") or {}

    out = [f"flowchart {'LR' if runs_across(flow, boxes) else 'TD'}"]
    own = [key for key in CHART_COLORS if key == "page" and look.get(key)]
    out += [f"    %% @chart {' '.join(f'{key}={look[key]}' for key in own)}"] if own else []
    styles = []
    for i in reading_order(flow):
        node = nodes[i]
        shape = node.get("shape") or ("decision" if leaving.count(i) > 1 else "process")
        out.append(f"    {keys[i]}{_drawn(shape, node['label'])}")
        if shape in _CLOSEST:
            styles.append(f"    %% {keys[i]}: @{shape.replace('_', '-')}")
        colors = _css(node, NODE_COLORS)
        styles += [f"    style {keys[i]} {colors}"] if colors else []
    taken = {key.lower() for key in keys.values()}
    out += _frames(flow, keys, taken)
    kinds = [edge.get("kind", "straight") for edge in flow["edges"]]
    for number, edge in enumerate(flow["edges"]):
        label = _escaped(edge.get("label") or "")
        link = "-.->" if edge.get("dashed") else "-->"
        middle = f'{link}|"{label}"|' if label else link
        out.append(f"    {keys[edge['from']]} {middle} {keys[edge['to']]}")
        curve = _CURVES.get(kinds[number])
        words = [f"interpolate {curve}"] if curve else []
        words += [f"stroke:{edge['stroke']}"] if edge.get("stroke") else []
        styles += [f"    linkStyle {number} {' '.join(words)}"] if words else []
        remarks = [f"@{mark}" for mark in MARKS[1:] if edge.get(mark)]
        remarks += ["@zigzag"] if kinds[number] == "zigzag" else []
        styles += [f"    %% link {number}: {' '.join(remarks)}"] if remarks else []
    noted = [i for i in reading_order(flow) if nodes[i].get("note")]
    for i in noted:
        key = to_name(f"about {i}", taken)
        taken.add(key)
        out.append(f'    {key}@{{ shape: comment, label: "{_escaped(nodes[i]["note"])}" }}')
        out.append(f"    {keys[i]} -.- {key}")
    usual = _css(look, NODE_COLORS)
    first = [f"    classDef default {usual}"] if usual else []
    words = ["interpolate linear"] if any(kind in _CURVES for kind in kinds) else []
    words += [f"stroke:{look['arrow']}"] if look.get("arrow") else []
    first += [f"    linkStyle default {' '.join(words)}"] if words else []
    return "\n".join([*out, *first, *styles]) + "\n"


def _frames(flow: Flow, keys: dict[str, str], taken: set[str]) -> list[str]:
    """Groups and lanes as subgraphs, and the legend as a comment."""
    out = []
    for frame in flow.get("frames") or []:
        label = " ".join((frame.get("label") or "").split())
        if frame["kind"] == "key":
            out.append(f"    %% @key {label}".rstrip())
            continue
        steps = [keys[i] for i in frame["steps"] if i in keys]
        key = to_name(label or frame["kind"], taken, frame["kind"])
        taken.add(key)
        title = _escaped(label) or " "
        out += [f'    subgraph {key}["{title}"]', *(f"        {step}" for step in steps), "    end"]
        out += [f"    %% {key}: @lane"] if frame["kind"] == "lane" else []
    return out


def rename_mermaid(code: str, node_id: str, label: str, taken: set[str]) -> tuple[str, str]:
    """(code, new step name) with a new label. Everything else in the code stays as it is."""
    reader = _Reader(code)
    names = _ids(reader)
    node = next(n for n in reader.nodes.values() if names[n.key] == node_id)
    name = to_name(label, taken)
    swaps = []
    if node.drawn:
        swaps.append((*node.drawn, _drawn(node.shape or "process", label)))
    else:
        end = node.uses[0][1]
        swaps.append((end, end, f'["{_escaped(label)}"]'))
    if node.key.isidentifier() and not _SHORT.fullmatch(node.key):
        swaps += [(*use, _to_key(name)) for use in node.uses]
    return _swapped(code, swaps), name


def _swapped(code: str, swaps: list[tuple[int, int, str]]) -> str:
    for start, end, text in sorted(swaps, reverse=True):
        code = code[:start] + text + code[end:]
    return code


def restyle_mermaid(code: str, target: str | list[str], look: dict) -> str:
    """The code with another look for one node or link. The rest stays as it is."""
    reader = _Reader(code)
    names = _ids(reader)
    if isinstance(target, str):
        node = next(n for n in reader.nodes.values() if names[n.key] == target)
        shape, swaps = look.get("shape") or "process", []
        if shape != (reader.look_of(node.key).get("shape") or "process"):
            at = node.drawn or (node.uses[0][1], node.uses[0][1])
            swaps.append((*at, _drawn(shape, node.label or node.key)))
        key = re.escape(node.key)
        old = re.compile(rf"[ \t]*(?:style[ \t]+{key}[ \t]|%%[ \t]*{key}:[ \t]*@)[^\n]*(?:\n|$)")
        new = [f"    %% {node.key}: @{shape.replace('_', '-')}"] if shape in _CLOSEST else []
        colors = _css(look, NODE_COLORS)
        new += [f"    style {node.key} {colors}"] if colors else []
        return _with_lines(_swapped(code, swaps), old, new)

    edge = next(e for e in reader.edges if [names[e.source], names[e.target]] == target)
    label, swaps = look.get("label") or "", []
    if label != edge.label or bool(look.get("dashed")) != edge.dashed:
        back = "<" if code[edge.span[0]] == "<" else ""
        link = back + ("-.->" if look.get("dashed") else "-->")
        swaps.append((*edge.span, f'{link}|"{_escaped(label)}"|' if label else link))
    usual = reader.link_styles.get("default", {}).get("kind", "straight")
    kind = look.get("kind", "straight")
    kind = "straight" if kind == "zigzag" else kind
    words = [f"interpolate {_CURVES.get(kind, 'linear')}"] if kind != usual else []
    words += [f"stroke:{look['stroke']}"] if look.get("stroke") else []
    new = [f"    linkStyle {edge.number} {' '.join(words)}"] if words else []
    remarks = [f"@{mark}" for mark in MARKS[1:] if look.get(mark)]
    remarks += ["@zigzag"] if look.get("kind") == "zigzag" else []
    new += [f"    %% link {edge.number}: {' '.join(remarks)}"] if remarks else []
    old = re.compile(
        rf"[ \t]*(?:linkStyle[ \t]+{edge.number}[ \t]|%%[ \t]*link {edge.number}:)[^\n]*(?:\n|$)"
    )
    return _with_lines(_swapped(code, swaps), old, new)


def _with_lines(code: str, old: re.Pattern[str], new: list[str]) -> str:
    """The code without the old lines, and with new ones at the end."""
    lines = [line for line in code.splitlines(keepends=True) if not old.fullmatch(line)]
    text = "".join(lines)
    if new and text and not text.endswith("\n"):
        text += "\n"
    return text + "".join(f"{line}\n" for line in new)
