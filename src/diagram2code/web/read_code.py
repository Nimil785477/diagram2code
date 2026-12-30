# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Read a flow back from code, without running the code."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field

from .flow import CodeError, Flow, to_label
from .look import Look, read_arrow, read_chart, read_frame, read_node, read_note
from .mermaid import read_mermaid

_NOT_STEPS = {"run", "main"}


@dataclass
class _Step:
    name: str
    line: int
    label: str
    exits: list[tuple[str, str, int, Look]] = field(default_factory=list)  # target, label, line
    look: Look = field(default_factory=dict)
    every: bool = False  # goes on along all of its ways out


def read_code(code: str, language: str) -> Flow:
    if language == "mermaid":
        return read_mermaid(code)
    reader = {"python": _python, "javascript": _javascript}.get(language)
    if reader is None:
        raise ValueError(f"Unknown language: {language}")
    steps, start, remarks = reader(code)
    look = next((found for text, line in remarks if (found := read_chart(text, line))), {})
    frames = [found for text, _ in remarks if (found := read_frame(text))]
    if not steps:
        raise CodeError("No steps yet. A step is a function that takes ctx.", 1)

    names: dict[str, _Step] = {}
    for step in steps:
        if step.name in names:
            raise CodeError(f"There are two steps called {step.name}.", step.line)
        names[step.name] = step
    for target, line in start:
        if target not in names:
            raise CodeError(f"START names {target}, but there is no such step.", line)

    edges: list[dict] = []
    for step in steps:
        for target, label, line, arrow in step.exits:
            if target not in names:
                raise CodeError(f"{step.name} returns {target}, but there is no such step.", line)
            same = [e for e in edges if e["from"] == step.name and e["to"] == target]
            if not same:
                # The generated code uses the target's name when a branch has no text of its own.
                label = "" if label == target else label
                edge = {"from": step.name, "to": target, "label": label, "line": line}
                edges.append({**edge, **arrow})
    return {
        "nodes": [
            {
                "id": s.name,
                "label": s.label,
                "line": s.line,
                **({"shape": "process", "every": True} if s.every else {}),
                **s.look,
            }
            for s in steps
        ],
        "edges": edges,
        **({"look": look} if look else {}),
        **({"frames": frames} if frames else {}),
    }


# -- Python ----------------------------------------------------------------------------------


def _look_above(comments: list[tuple[int, str]]) -> Look:
    """The look and the note in the comments right above a step, given as (line, text)."""
    looks = [look for line, text in comments if (look := read_node(text, line)) is not None]
    notes = [note for _, text in comments if (note := read_note(text))]
    return {**(looks[0] if looks else {}), **({"note": notes[0]} if notes else {})}


Remarks = list[tuple[str, int]]  # comments about the whole chart, and their lines


def _python(code: str) -> tuple[list[_Step], list[tuple[str, int]], Remarks]:
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        raise CodeError(f"Python cannot read this line: {error.msg}.", error.lineno or 1) from None
    lines = code.splitlines()
    steps, start = [], []
    remarks = [(t.strip()[1:], i) for i, t in enumerate(lines, 1) if t.startswith("#")]
    for item in tree.body:
        if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
            if item.name in _NOT_STEPS or not item.args.args or item.args.args[0].arg != "ctx":
                continue
            label = " ".join((ast.get_docstring(item) or "").split()) or to_label(item.name)
            step = _Step(item.name, item.lineno, label)
            _python_exits(item.body, "", step, lines)
            above = min([item.lineno, *(d.lineno for d in item.decorator_list)]) - 1
            comments = []
            while above > 0 and lines[above - 1].startswith("#"):
                comments.append((above, lines[above - 1][1:]))
                above -= 1
            step.look = _look_above(comments)
            steps.append(step)
        elif isinstance(item, ast.Assign) and isinstance(item.value, ast.List | ast.Tuple):
            if any(isinstance(t, ast.Name) and t.id == "START" for t in item.targets):
                start = [(e.id, e.lineno) for e in item.value.elts if isinstance(e, ast.Name)]
    return steps, start, remarks


def _python_exits(body: list[ast.stmt], why: str, step: _Step, lines: list[str]) -> None:
    for item in body:
        if isinstance(item, ast.Return):
            _python_return(item.value, why, step, lines)
        elif isinstance(item, ast.If):
            _python_exits(item.body, _python_reason(item.test), step, lines)
            _python_exits(item.orelse, why, step, lines)
        elif isinstance(item, ast.Match):
            for case in item.cases:
                text = ast.unparse(case.pattern).strip("'\"")
                _python_exits(case.body, "" if text == "_" else text, step, lines)
        elif isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        else:
            for name in ("body", "orelse", "finalbody"):
                _python_exits(getattr(item, name, []), why, step, lines)
            for handler in getattr(item, "handlers", []):
                _python_exits(handler.body, why, step, lines)


def _python_return(value: ast.expr | None, why: str, step: _Step, lines: list[str]) -> None:
    if isinstance(value, ast.Name):
        # Columns count bytes, and the text before them may have letters of several bytes.
        rest = lines[value.lineno - 1].encode()[value.end_col_offset :].decode()
        comment, look = read_arrow(rest.partition("#")[2].strip(), value.lineno)
        step.exits.append((value.id, comment or why, value.lineno, look))
    elif isinstance(value, ast.List | ast.Tuple):
        names = [item for item in value.elts if isinstance(item, ast.Name)]
        step.every = step.every or len(names) > 1
        for item in names:
            # A comment belongs to the last step before it.
            alone = item is names[-1] or item.lineno != names[names.index(item) + 1].lineno
            if alone:
                _python_return(item, why, step, lines)
            else:
                step.exits.append((item.id, why, item.lineno, {}))
    elif isinstance(value, ast.IfExp):
        _python_return(value.body, _python_reason(value.test), step, lines)
        _python_return(value.orelse, why, step, lines)


def _python_reason(test: ast.expr) -> str:
    """Text for a branch: what it is compared with, or the condition itself."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
        value = test.comparators[0]
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value
    return _shorten(ast.unparse(test))


def _shorten(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 32 else text[:31] + "…"


# -- JavaScript ------------------------------------------------------------------------------

_JS_TOKEN = re.compile(
    r"""
    (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<string>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`)
  | (?P<word>[A-Za-z_$][\w$]*)
  | (?P<number>\d[\w.]*)
  | (?P<arrow>=>)
  | (?P<mark>[^\s])
    """,
    re.VERBOSE | re.DOTALL,
)
_CLOSES = {"(": ")", "[": "]", "{": "}"}


@dataclass
class _Token:
    kind: str
    text: str
    start: int
    end: int
    line: int


class _JavaScript:
    def __init__(self, code: str) -> None:
        self.code = code
        self.tokens: list[_Token] = []
        self.comments: list[_Token] = []
        for match in _JS_TOKEN.finditer(code):
            token = _Token(
                match.lastgroup or "",
                match.group(),
                match.start(),
                match.end(),
                code.count("\n", 0, match.start()) + 1,
            )
            (self.comments if token.kind == "comment" else self.tokens).append(token)
        self.pairs = self._match_brackets()

    def _match_brackets(self) -> dict[int, int]:
        pairs, open_ = {}, []
        for i, token in enumerate(self.tokens):
            if token.kind != "mark":
                continue
            if token.text in "\"'`":
                raise CodeError("This text is missing its closing quote.", token.line)
            if token.text in _CLOSES:
                open_.append(i)
            elif token.text in _CLOSES.values():
                if not open_:
                    raise CodeError(f"This {token.text} has nothing to close.", token.line)
                opener = self.tokens[open_[-1]]
                if _CLOSES[opener.text] != token.text:
                    raise CodeError(f"This {opener.text} is never closed.", opener.line)
                pairs[open_.pop()] = i
        if open_:
            token = self.tokens[open_[-1]]
            raise CodeError(f"This {token.text} is never closed.", token.line)
        return pairs

    def text(self, i: int) -> str:
        return self.tokens[i].text if 0 <= i < len(self.tokens) else ""

    def source(self, first: int, last: int) -> str:
        return self.code[self.tokens[first].start : self.tokens[last].end]


def _javascript(code: str) -> tuple[list[_Step], list[tuple[str, int]], Remarks]:
    js = _JavaScript(code)
    remarks = [(c.text[2:], c.line) for c in js.comments if c.text.startswith("//")]
    steps: list[_Step] = []
    start: list[tuple[str, int]] = []
    i = 0
    while i < len(js.tokens):
        found = _js_function(js, i)
        if found:
            name, name_at, params, body = found
            if name not in _NOT_STEPS and js.text(params + 1) == "ctx":
                begins = js.tokens[i].start
                step = _Step(name, js.tokens[name_at].line, _js_label(js, begins) or to_label(name))
                _js_block(js, body + 1, js.pairs[body], "", step)
                step.look = _look_above(_js_above(js, begins))
                steps.append(step)
            i = js.pairs[body] + 1
        elif js.text(i) == "START" and js.text(i + 1) == "=" and js.text(i + 2) == "[":
            close = js.pairs[i + 2]
            start = [(t.text, t.line) for t in js.tokens[i + 3 : close] if t.kind == "word"]
            i = close + 1
        else:
            i = js.pairs.get(i, i) + 1
    return steps, start, remarks


def js_words(code: str) -> list[tuple[str, int]]:
    """Every word of the code with its place, without comments and texts."""
    return [(t.text, t.start) for t in _JavaScript(code).tokens if t.kind == "word"]


def js_step_ends(code: str) -> list[tuple[str, int, int]]:
    """(name, start, end) of every function that stands on its own."""
    js, found, i = _JavaScript(code), [], 0
    while i < len(js.tokens):
        function = _js_function(js, i)
        if function:
            last = js.pairs[function[3]]
            end = js.tokens[last].end + (js.text(last + 1) == ";")
            found.append((function[0], js.tokens[i].start, end))
            i = last + 1
        else:
            i = js.pairs.get(i, i) + 1
    return found


def _js_above(js: _JavaScript, begins: int) -> list[tuple[int, str]]:
    """The // comments above a step, with or without its /** label */ in between."""
    found = []
    for comment in reversed(js.comments):
        if comment.end <= begins:
            if js.code[comment.end : begins].strip():
                break
            begins = comment.start
            if comment.text.startswith("//"):
                found.append((comment.line, comment.text[2:]))
    return found


def _js_function(js: _JavaScript, i: int) -> tuple[str, int, int, int] | None:
    """(name, name token, opening parenthesis, opening brace) of a function starting at i."""
    at = i + 1 if js.text(i) == "async" else i
    if js.text(at) == "function" and js.text(at + 2) == "(":
        body = js.pairs[at + 2] + 1
        return (js.text(at + 1), at + 1, at + 2, body) if js.text(body) == "{" else None
    if js.text(i) in {"const", "let", "var"} and js.text(i + 2) == "=":
        params = i + 4 if js.text(i + 3) == "async" else i + 3
        if js.text(params) == "(" and js.text(js.pairs[params] + 1) == "=>":
            body = js.pairs[params] + 2
            if js.text(body) == "{":
                return js.text(i + 1), i + 1, params, body
    return None


def _js_label(js: _JavaScript, begins: int) -> str:
    """The /** comment */ directly above a step."""
    for comment in reversed(js.comments):
        if comment.end <= begins:
            if comment.text.startswith("/**") and not js.code[comment.end : begins].strip():
                return " ".join(re.sub(r"^\s*\*", "", comment.text[3:-2], flags=re.M).split())
            break
    return ""


def _js_block(js: _JavaScript, i: int, end: int, why: str, step: _Step) -> None:
    here = why
    while i < end:
        word = js.text(i)
        if word == "case":
            colon = next((k for k in range(i, end) if js.text(k) == ":"), end)
            here = js.source(i + 1, colon - 1).strip("\"'`") if colon > i + 1 else why
            i = colon + 1
        elif word == "default" and js.text(i + 1) == ":":
            here, i = why, i + 2
        else:
            i = _js_statement(js, i, end, here, step)


def _js_statement(js: _JavaScript, i: int, end: int, why: str, step: _Step) -> int:
    """Read one statement and return the position after it."""
    word = js.text(i)
    if word == "{":
        _js_block(js, i + 1, js.pairs[i], why, step)
        return js.pairs[i] + 1
    if word == "if" and js.text(i + 1) == "(":
        close = js.pairs[i + 1]
        i = _js_statement(js, close + 1, end, _js_reason(js, i + 2, close - 1), step)
        if js.text(i) == "else" and i < end:
            i = _js_statement(js, i + 1, end, why, step)
        return i
    if word in {"for", "while", "switch", "catch"} and js.text(i + 1) == "(":
        return _js_statement(js, js.pairs[i + 1] + 1, end, why, step)
    if word in {"else", "do", "try", "finally"}:
        return i + 1
    inner = _js_function(js, i)
    if inner:
        return js.pairs[inner[3]] + 1

    first = i
    while i < end and js.text(i) != ";":
        if i > first and js.tokens[i].line > js.tokens[i - 1].line and i not in js.pairs:
            break  # a new line ends the statement when there is no semicolon
        i = js.pairs.get(i, i) + 1
    if word == "return":
        _js_return(js, first + 1, i, why, step)
    return i + 1 if js.text(i) == ";" else max(i, first + 1)


def _js_return(js: _JavaScript, first: int, end: int, why: str, step: _Step) -> None:
    question = next((k for k in range(first, end) if js.text(k) == "?"), None)
    colon = next((k for k in range(first, end) if js.text(k) == ":"), None)
    if question and colon and colon > question:
        _js_return(js, question + 1, colon, _js_reason(js, first, question - 1), step)
        _js_return(js, colon + 1, end, why, step)
        return
    if js.text(first) == "[" and js.pairs.get(first) == end - 1:
        names = [k for k in range(first + 1, end - 1) if js.tokens[k].kind == "word"]
        step.every = step.every or len(names) > 1
        for k in names:
            _js_return(js, k, k + 1, why, step)
        return
    if end - first == 1 and js.tokens[first].kind == "word":
        token = js.tokens[first]
        if token.text not in {"null", "undefined"}:
            rest = js.code[token.end :].partition("\n")[0]
            note = re.match(r"\s*\]?\s*[;,]?\s*//\s*(.*)", rest)
            label, look = read_arrow(note[1] if note else "", token.line)
            step.exits.append((token.text, label or why, token.line, look))


def _js_reason(js: _JavaScript, first: int, last: int) -> str:
    if last < first:
        return ""
    end = js.tokens[last]
    equals = [js.text(k) for k in range(max(first, last - 3), last)]
    if end.kind == "string" and equals[-2:] == ["=", "="]:
        try:
            return str(
                json.loads('"' + end.text[1:-1].replace('\\"', '"').replace('"', '\\"') + '"')
            )
        except ValueError:
            return end.text[1:-1]
    return _shorten(js.source(first, last))
