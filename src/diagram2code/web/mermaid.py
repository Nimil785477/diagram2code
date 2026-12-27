"""Mermaid flowcharts, as used in GitHub, GitLab and mermaid.live, to and from a flow.

Only the flowchart part of Mermaid is covered. Styling, classes and subgraph frames are skipped.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

from .flow import CodeError, Flow, reading_order, runs_across, to_name

_KEYWORDS = {"end", "subgraph", "graph", "flowchart", "direction", "style", "class", "click"}
_KEYWORDS |= {"classdef", "linkstyle", "default"}

_HEADER = re.compile(r"(?:flowchart|graph)(?:-elk)?(?:[ \t]+(TB|TD|BT|RL|LR))?[ \t]*(?=;|$)")
_OTHER = re.compile(
    r"(?:\w*[dD]iagram(?:-v\d)?|gantt|pie|mindmap|timeline|journey|gitGraph|C4\w+|architecture\S*"
    r"|block\S*|quadrantChart|sankey\S*|xychart\S*|kanban|packet\S*|zenuml)\b"
)
_SKIPPED = re.compile(
    r"(?:subgraph|end|direction|classDef|class|style|linkStyle|click|accTitle|accDescr)\b"
)
_ID = re.compile(r"\w+(?:[-.](?![-.>=])\w+)*")
_SHORT = re.compile(r"[A-Z]{1,2}\d{0,3}")  # A, B1: names nobody would give a function
_SHAPES = [  # longest opening first
    ("(((", (")))",)),
    ("((", ("))",)),
    ("([", ("])",)),
    ("[[", ("]]",)),
    ("[(", (")]",)),
    ("[/", ("/]", "\\]")),
    ("[\\", ("\\]", "/]")),
    ("{{", ("}}",)),
    ("[", ("]",)),
    ("(", (")",)),
    ("{", ("}",)),
    (">", ("]",)),
]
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


class _Reader:
    def __init__(self, code: str) -> None:
        self.code = code
        self.nodes: dict[str, _Node] = {}
        self.edges: list[tuple[str, str, str]] = []
        self.direction = "TD"
        self._read()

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
            elif not text or text.startswith(("%%", "```")):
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
            elif self._ends(at) or _SKIPPED.match(self.code, at) and not self._is_node(at):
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
            label = ""
            hidden = bool(link and link[2])
            if link:
                at = link.end()
                piped = _LINK_LABEL.match(self.code, at)
                if piped:
                    label, at = piped[1], piped.end()
            else:
                link = _TEXT_LINK.match(self.code, at)
                if not link:
                    raise self._unexpected(at)
                label, at = link[2], link.end()
            at = self._blank(at)
            if self._ends(at):
                raise CodeError(
                    "This arrow leads nowhere. Add a step after it.", self._line(at - 1)
                )
            before = group
            group, at = self._group(at)
            for a in before:
                for b in group:
                    if not hidden:
                        self.edges.append((a, b, _plain(label)))
                        if link[1] == "<":
                            self.edges.append((b, a, _plain(label)))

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
        for opening, closings in _SHAPES:
            if self.code.startswith(opening, at):
                label, end = self._label(at + len(opening), opening, closings)
                node.label, node.drawn, node.line = label, (at, end), self._line(at)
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
                    node.drawn = (at, end + 1)
                at = end + 1
        style = re.compile(r":::[\w,-]+").match(self.code, at)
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
    edges: list[dict[str, str]] = []
    for a, b, label in reader.edges:
        edge = {"from": names[a], "to": names[b], "label": label}
        if not any((e["from"], e["to"]) == (edge["from"], edge["to"]) for e in edges):
            edges.append(edge)
    nodes = [
        {"id": names[n.key], "key": n.key, "label": n.label or n.key, "line": n.line}
        for n in reader.nodes.values()
    ]
    return {"nodes": nodes, "edges": edges, "across": reader.direction in {"LR", "RL"}}


def write_mermaid(flow: Flow) -> str:
    nodes = {node["id"]: node for node in flow["nodes"]}
    keys = {i: node.get("key") or _to_key(i) for i, node in nodes.items()}
    if len(set(keys.values())) < len(keys):
        keys = {i: _to_key(i) for i in nodes}
    boxes = {i: node["bbox"] for i, node in nodes.items() if "bbox" in node}
    leaving = [edge["from"] for edge in flow["edges"]]
    arriving = {edge["to"] for edge in flow["edges"]}

    out = [f"flowchart {'LR' if runs_across(flow, boxes) else 'TD'}"]
    for i in reading_order(flow):
        left, right = "[", "]"
        if leaving.count(i) > 1:
            left, right = "{", "}"
        elif i not in arriving or i not in leaving:
            left, right = "([", "])"
        out.append(f'    {keys[i]}{left}"{_escaped(nodes[i]["label"])}"{right}')
    for edge in flow["edges"]:
        label = _escaped(edge.get("label") or "")
        middle = f'-->|"{label}"|' if label else "-->"
        out.append(f"    {keys[edge['from']]} {middle} {keys[edge['to']]}")
    return "\n".join(out) + "\n"


def rename_mermaid(code: str, node_id: str, label: str, taken: set[str]) -> tuple[str, str]:
    """(code, new step name) with a new label. Everything else in the code stays as it is."""
    reader = _Reader(code)
    names = _ids(reader)
    node = next(n for n in reader.nodes.values() if names[n.key] == node_id)
    name = to_name(label, taken)
    swaps = []
    if node.drawn:
        old = code[slice(*node.drawn)]
        shape = next((s for s in _SHAPES if old.startswith(s[0])), None)
        closing = next((c for c in shape[1] if old.endswith(c)), "]") if shape else "]"
        opening = shape[0] if shape else "["
        swaps.append((*node.drawn, f'{opening}"{_escaped(label)}"{closing}'))
    else:
        end = node.uses[0][1]
        swaps.append((end, end, f'["{_escaped(label)}"]'))
    if node.key.isidentifier() and not _SHORT.fullmatch(node.key):
        swaps += [(*use, _to_key(name)) for use in node.uses]
    for start, end, text in sorted(swaps, reverse=True):
        code = code[:start] + text + code[end:]
    return code, name
