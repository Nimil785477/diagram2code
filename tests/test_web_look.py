"""Shapes, colours and curves: from a picture into code, and back."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from diagram2code.web import api
from diagram2code.web.flow import to_name
from diagram2code.web.look import SHAPES
from diagram2code.web.read_code import CodeError, read_code
from diagram2code.web.write_code import LANGUAGES, write_code


def _all_looks() -> dict:
    nodes = [
        {"id": to_name(s), "label": s, "shape": s, "fill": "#dae8fc", "bbox": [0, 90 * i, 99, 50]}
        for i, s in enumerate(SHAPES)
    ]
    nodes[2] |= {"stroke": "#6c8ebf", "text": "red"}
    looks = [{}, {"kind": "curved"}, {"kind": "elbow", "stroke": "#b85450"}, {"dashed": True}]
    edges = [
        {"from": a["id"], "to": b["id"], "label": "go on" if i % 3 else "", **looks[i % 4]}
        for i, (a, b) in enumerate(zip(nodes, nodes[1:], strict=False))
    ]
    return {"nodes": nodes, "edges": edges, "look": {"page": "#fffdf5", "arrow": "#555555"}}


def _seen(flow: dict) -> tuple:
    nodes = {
        n["id"]: (
            n["label"],
            n.get("shape", "process"),
            n.get("fill"),
            n.get("stroke"),
            n.get("text"),
        )
        for n in flow["nodes"]
    }
    edges = {
        (e["from"], e["to"]): (e["label"], e.get("kind"), e.get("dashed"), e.get("stroke"))
        for e in flow["edges"]
    }
    return nodes, edges, flow.get("look")


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_look_survives_the_way_through_code(language: str) -> None:
    flow = _all_looks()
    assert _seen(read_code(write_code(flow, language), language)) == _seen(flow)


@pytest.mark.parametrize("language", LANGUAGES)
def test_a_plain_flow_has_no_look_in_its_code(language: str) -> None:
    nodes = [{"id": i, "label": i, "bbox": [0, 0, 9, 9]} for i in ("first", "last")]
    code = write_code(
        {"nodes": nodes, "edges": [{"from": "first", "to": "last", "label": ""}]}, language
    )
    assert "@" not in code and "style" not in code.lower()


@pytest.mark.parametrize("language", LANGUAGES)
def test_changing_one_look_leaves_the_rest_of_the_code_alone(language: str) -> None:
    nodes = [{"id": i, "label": i, "bbox": [0, 0, 9, 9]} for i in ("ask", "yes_way", "no_way")]
    edges = [
        {"from": "ask", "to": "yes_way", "label": "Yes"},
        {"from": "ask", "to": "no_way", "label": "No"},
    ]
    before = api.write({"nodes": nodes, "edges": edges}, language)

    def change(answer: dict, target, look: dict) -> dict:
        done = api.restyle(answer["code"], language, target, look, answer["flow"])
        assert "problem" not in done
        return done

    styled = change(before, "no_way", {"shape": "sort", "fill": "lightblue"})
    styled = change(styled, ["ask", "yes_way"], {"kind": "curved", "dashed": True, "label": "Yes"})
    step = next(n for n in styled["flow"]["nodes"] if n["id"] == "no_way")
    way = next(e for e in styled["flow"]["edges"] if e["to"] == "yes_way")
    assert (step["shape"], step["fill"]) == ("sort", "lightblue")
    assert (way["kind"], way["dashed"], way["label"]) == ("curved", True, "Yes")

    plain = change(styled, "no_way", {})
    plain = change(plain, ["ask", "yes_way"], {"label": "Yes"})
    assert plain["code"] == before["code"]


def test_only_real_colours_reach_the_page() -> None:
    code = "# @data fill={}\ndef a(ctx):\n    return None\n"
    assert read_code(code.format("LightBlue"), "python")["nodes"][0]["fill"] == "lightblue"
    for bad in ("#12", "url(x)", "red;x"):
        with pytest.raises(CodeError) as error:
            read_code(code.format(bad), "python")
        assert error.value.line == 1
    with pytest.raises(api.RequestError):
        flow = api.read(code.format("red"), "python")["flow"]
        api.restyle(code.format("red"), "python", "a", {"fill": "url(x)"}, flow)


def test_ordinary_comments_are_left_alone() -> None:
    code = "# @todo: ask Nimil\ndef a(ctx):\n    return b  # mail me@home.dk\n"
    code += "\ndef b(ctx):\n    pass\n"
    flow = read_code(code, "python")
    assert "shape" not in flow["nodes"][0]
    assert flow["edges"][0]["label"] == "mail me@home.dk"


def test_mermaid_styles_written_by_others_are_read() -> None:
    chart = """flowchart LR
    A[Start]:::warm -.-> B{Ready?}
    B -->|yes| C@{ shape: cyl, label: "Orders" }
    B --> A
    classDef warm fill:#ffe6cc,stroke:#d79b00,stroke-width:2px
    classDef default fill:#fff,color:#333
    style C fill:#dae8fc
    linkStyle 1,2 stroke:#ff0000,stroke-width:4px
    """
    flow = read_code(chart, "mermaid")
    start, ready, orders = flow["nodes"]
    assert (start["fill"], start["stroke"]) == ("#ffe6cc", "#d79b00")
    assert (ready["shape"], orders["shape"], orders["fill"]) == ("decision", "database", "#dae8fc")
    assert flow["look"] == {"fill": "#fff", "text": "#333"}
    assert [e.get("stroke") for e in flow["edges"]] == [None, "#ff0000", "#ff0000"]
    assert flow["edges"][0]["dashed"]


def _colored_chart() -> bytes:
    """A blue box, a yellow diamond and a green cylinder, joined by a line, a curve and an elbow."""
    img = np.full((620, 760, 3), 255, np.uint8)
    line = (90, 60, 40)
    cv2.rectangle(img, (60, 60), (220, 130), (252, 232, 218), -1)
    cv2.rectangle(img, (60, 60), (220, 130), line, 2, cv2.LINE_AA)
    diamond = np.array([(140, 230), (240, 290), (140, 350), (40, 290)])
    cv2.fillPoly(img, [diamond], (204, 242, 255))
    cv2.polylines(img, [diamond], True, line, 2, cv2.LINE_AA)
    cv2.rectangle(img, (520, 255), (680, 325), (212, 232, 213), -1)
    cv2.rectangle(img, (520, 255), (680, 325), line, 2, cv2.LINE_AA)
    cv2.rectangle(img, (520, 480), (680, 550), line, 2, cv2.LINE_AA)
    red = (40, 40, 200)
    cv2.arrowedLine(img, (140, 131), (140, 228), red, 2, cv2.LINE_AA, tipLength=0.13)
    t = np.linspace(0, 1, 60)[:, None]
    curve = (1 - t) ** 2 * (240, 290) + 2 * t * (1 - t) * (380, 120) + t**2 * (512, 286)
    cv2.polylines(img, [np.rint(curve).astype(np.int32)], False, red, 2, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([(519, 290), (506, 284), (513, 275)])], red, cv2.LINE_AA)
    cv2.polylines(img, [np.array([(140, 351), (140, 515), (505, 515)])], False, red, 2, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([(519, 515), (505, 509), (505, 521)])], red, cv2.LINE_AA)
    return cv2.imencode(".png", img)[1].tobytes()


def test_a_coloured_chart_keeps_its_shapes_colours_and_ways() -> None:
    flow = api.detect(_colored_chart())["flow"]
    by_place = {tuple(v // 100 for v in n["bbox"][:2]): n for n in flow["nodes"]}
    assert [by_place[p]["shape"] for p in ((0, 0), (0, 2), (5, 2))] == [
        "process",
        "decision",
        "process",
    ]

    def near(color: str, red: int, green: int, blue: int) -> bool:
        parts = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
        return max(abs(p - q) for p, q in zip(parts, (red, green, blue), strict=True)) <= 6

    assert near(by_place[(0, 0)]["fill"], 218, 232, 252)
    assert near(by_place[(0, 2)]["fill"], 255, 242, 204)
    assert near(by_place[(5, 2)]["fill"], 213, 232, 212)
    assert near(flow["look"]["arrow"], 200, 40, 40)
    names = {place: node["id"] for place, node in by_place.items()}
    kinds = {(e["from"], e["to"]): e.get("kind") for e in flow["edges"]}
    choice = names[(0, 2)]
    assert kinds[(names[(0, 0)], choice)] is None
    assert kinds[(choice, names[(5, 2)])] == "curved"
    assert kinds[(choice, names[(5, 4)])] == "elbow"

    # The way of an arrow stays with the diagram while its steps stay, in every language.
    for language in LANGUAGES:
        flow = api.write(flow, language)["flow"]
        assert all(len(edge["path"]) >= 2 for edge in flow["edges"])
