from __future__ import annotations

import pytest

from diagram2code.web import api
from diagram2code.web.flow import CodeError
from diagram2code.web.mermaid import read_mermaid, write_mermaid

SHOPPING = """flowchart TD
    A[Christmas] -->|Get money| B(Go shopping)
    B --> C{Let me think}
    C -->|One| D[Laptop]
    C -->|Two| E[iPhone]
    C -->|Three| F[fa:fa-car Car]
"""


def _arrows(flow: dict) -> list[tuple[str, str, str]]:
    return [(e["from"], e["to"], e["label"]) for e in flow["edges"]]


def _labels(flow: dict) -> dict[str, str]:
    return {node["id"]: node["label"] for node in flow["nodes"]}


def test_a_chart_becomes_python_that_follows_the_branches() -> None:
    flow = api.read(SHOPPING, "mermaid")["flow"]
    assert _arrows(flow) == [
        ("christmas", "go_shopping", "Get money"),
        ("go_shopping", "let_me_think", ""),
        ("let_me_think", "laptop", "One"),
        ("let_me_think", "iphone", "Two"),
        ("let_me_think", "car", "Three"),
    ]
    space: dict = {"__name__": "generated"}
    exec(api.write(flow, "python")["code"], space)
    assert space["let_me_think"]({"let_me_think": "Two"}) is space["iphone"]
    assert space["let_me_think"]({}) is space["car"]


@pytest.mark.parametrize(
    ("line", "arrows"),
    [
        ("one --> two --> three", {("one", "two", ""), ("two", "three", "")}),
        ("one & two --> three", {("one", "three", ""), ("two", "three", "")}),
        ("one -- not yet --> two", {("one", "two", "not yet")}),
        ("one -. maybe .-> two; two ==> one", {("one", "two", "maybe"), ("two", "one", "")}),
        ('one-->|"say #quot;no#quot;"|two', {("one", "two", 'say "no"')}),
        ("one <--> two", {("one", "two", ""), ("two", "one", "")}),
        ("one ~~~ two", set()),
        ("one:::red --- two %% a remark", {("one", "two", "")}),
        ("one-step --> two.b", {("one_step", "two_b", "")}),
    ],
)
def test_ways_to_write_an_arrow(line: str, arrows: set) -> None:
    assert set(_arrows(read_mermaid(f"graph LR\n{line}"))) == arrows


def test_shapes_quotes_and_lines_that_are_not_steps() -> None:
    code = (
        "---\ntitle: Pay\n---\n%% a remark\nflowchart LR\n  subgraph Shop [The shop]\n"
        '    a(["It\'s [open]"]) --> b[(Orders<br/>today)]\n  end\n'
        "  b --> c{{R&amp;D}} --> d[/In/]\n  d --> e(((Stop)))\n"
        "  classDef red fill:#f00\n  class a red\n  style b fill:#fff\n"
    )
    flow = read_mermaid(code)
    assert list(_labels(flow).values()) == ["It's [open]", "Orders today", "R&D", "In", "Stop"]
    assert [node["line"] for node in flow["nodes"]] == [7, 7, 9, 9, 10]


@pytest.mark.parametrize(
    ("code", "line", "words"),
    [
        ("", 1, "flowchart TD"),
        ("A --> B", 1, "starts with"),
        ("sequenceDiagram\n  A->>B: hi", 1, "this is a sequenceDiagram"),
        ("flowchart TD\n  A[Oops", 2, "never closed"),
        ('flowchart TD\n  A["Oops]', 2, "closing quote"),
        ("flowchart TD\n  A -->\n  B", 2, "leads nowhere"),
        ("flowchart TD\n  A B", 2, "does not expect"),
        ("flowchart TD\n", 1, "No steps yet"),
    ],
)
def test_problems_name_the_line(code: str, line: int, words: str) -> None:
    with pytest.raises(CodeError, match=words) as problem:
        read_mermaid(code)
    assert problem.value.line == line


def test_awkward_labels_and_names_survive() -> None:
    labels = ['say "no"', "a < b & c", "50% #1", "x|y", "{a} [b] (c)", "`tick`", "Über; so", "end"]
    names = ["end", "style", *(f"step_{i}" for i in range(6))]
    flow = {
        "nodes": [
            {"id": name, "label": label, "bbox": [0, 90 * i, 120, 60]}
            for i, (name, label) in enumerate(zip(names, labels, strict=True))
        ],
        "edges": [{"from": "end", "to": "style", "label": 'if "x" | > 5'}],
    }
    back = read_mermaid(write_mermaid(flow))
    assert _labels(back) == dict(zip(names, labels, strict=True))
    assert _arrows(back) == _arrows(flow)


def test_renaming_changes_one_label_and_leaves_the_rest_alone() -> None:
    flow = api.read(SHOPPING, "mermaid")["flow"]
    done = api.rename(SHOPPING, "mermaid", "go_shopping", "Go to the shop", flow)
    assert done["code"] == SHOPPING.replace("(Go shopping)", '("Go to the shop")')
    assert "go_to_the_shop" in _labels(done["flow"])
    where = {node["id"]: node["bbox"] for node in flow["nodes"]}
    moved = {node["id"]: node["bbox"] for node in done["flow"]["nodes"]}
    assert moved["go_to_the_shop"] == where["go_shopping"]
