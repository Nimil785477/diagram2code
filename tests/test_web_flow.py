from __future__ import annotations

import random
import subprocess
import sys

import cv2
import numpy as np
import pytest

from diagram2code.web import api
from diagram2code.web.read_code import CodeError, read_code
from diagram2code.web.write_code import LANGUAGES, write_code

BOTH = pytest.mark.parametrize("language", sorted(LANGUAGES))


def _flow(edges: list[tuple[str, str, str]], names: str = "abcd") -> dict:
    return {
        "nodes": [
            {"id": n, "label": f"Step {n}", "bbox": [i * 200, 0, 120, 60]}
            for i, n in enumerate(names)
        ],
        "edges": [{"from": a, "to": b, "label": why} for a, b, why in edges],
    }


def _arrows(flow: dict) -> set[tuple[str, str, str]]:
    return {(e["from"], e["to"], e["label"]) for e in flow["edges"]}


@BOTH
def test_any_flow_survives_the_trip_to_code_and_back(language: str) -> None:
    pick = random.Random(7)
    for _ in range(200):
        names = "abcdefg"[: pick.randint(1, 7)]
        pairs = {(pick.choice(names), pick.choice(names)) for _ in range(pick.randint(0, 10))}
        edges = [(a, b, pick.choice(["", "yes", 'say "no"', "> 5"])) for a, b in sorted(pairs)]
        flow = _flow(edges, names)

        back = read_code(write_code(flow, language), language)

        assert {(n["id"], n["label"]) for n in back["nodes"]} == {
            (n["id"], n["label"]) for n in flow["nodes"]
        }
        assert _arrows(back) == _arrows(flow)


def test_generated_python_follows_the_decision_and_stops_in_a_loop() -> None:
    code = write_code(_flow([("a", "b", ""), ("b", "c", "no"), ("b", "d", "")]), "python")
    space: dict = {"__name__": "generated"}
    exec(code, space)
    visited = []
    for name in "abcd":
        step = space[name]
        space[name] = lambda ctx, step=step, name=name: visited.append(name) or step(ctx)
    space["START"][:] = [space["a"]]
    space["run"]({"b": "no"})
    assert visited == ["a", "b", "c"]

    loop = write_code(_flow([("a", "b", ""), ("b", "a", "")], "ab"), "python")
    done = subprocess.run([sys.executable, "-c", loop], capture_output=True, timeout=30)
    assert done.returncode == 0


@pytest.mark.parametrize(
    ("language", "code"),
    [
        (
            "python",
            "def a(ctx):\n    x = 1\n    if ctx['n'] > 3:\n        return b\n"
            "    elif ctx.get('k') == 'stop':\n        return c\n    else:\n        return a\n"
            "def b(ctx): return c if ctx else None\ndef c(ctx): pass\ndef helper(x): return x\n",
        ),
        (
            "javascript",
            "function a(ctx) {\n  const x = {b: 1};  // return c\n  if (ctx['n'] > 3) return b\n"
            "  else if (ctx.k === 'stop') { return c; }\n  return a;\n}\n"
            "const b = (ctx) => { return ctx ? c : null; };\n"
            "function c(ctx) { log('return a;'); }\nfunction helper(x) { return x; }\n",
        ),
    ],
)
def test_hand_written_code_is_understood(language: str, code: str) -> None:
    flow = read_code(code, language)
    assert [n["id"] for n in flow["nodes"]] == ["a", "b", "c"]
    assert _arrows(flow) == {
        ("a", "b", "ctx['n'] > 3"),
        ("a", "c", "stop"),
        ("a", "a", ""),
        ("b", "c", "ctx"),
    }


@pytest.mark.parametrize(
    ("language", "code", "line", "words"),
    [
        ("python", "def a(ctx):\n    return b\n", 2, "a returns b"),
        ("python", "def a(ctx:\n    pass\n", 1, "never closed"),
        ("python", "def a(ctx): pass\ndef a(ctx): pass\n", 2, "two steps"),
        ("javascript", "function a(ctx) {\n  return b;\n}\n", 2, "a returns b"),
        ("javascript", "function a(ctx) {\n  if (ctx.x {\n}\n}\n", 2, "never closed"),
        ("javascript", "function a(ctx) {\n}\n}\n", 3, "nothing to close"),
        ("javascript", "function a(ctx) {\n", 1, "never closed"),
        ("python", "", 1, "No steps yet"),
    ],
)
def test_problems_name_the_line(language: str, code: str, line: int, words: str) -> None:
    with pytest.raises(CodeError, match=words) as problem:
        read_code(code, language)
    assert problem.value.line == line


@BOTH
def test_steps_stay_in_place_when_code_changes(language: str) -> None:
    flow = _flow([("a", "b", ""), ("b", "c", "")], "abc")
    before = api.write(flow, language)
    code = (
        before["code"]
        + {
            "python": "\ndef extra(ctx):\n    return c\n",
            "javascript": "\nfunction extra(ctx) { return c; }\n",
            "mermaid": "    extra --> c\n",
        }[language]
    )
    after = api.read(code, language, before["flow"])["flow"]

    old = {n["id"]: n["bbox"] for n in flow["nodes"]}
    new = {n["id"]: n["bbox"] for n in after["nodes"]}
    assert {k: new[k] for k in old} == old
    x, y, w, h = new["extra"]
    assert all(
        x >= bx + bw or bx >= x + w or y >= by + bh or by >= y + h
        for bx, by, bw, bh in old.values()
    )


@BOTH
def test_renaming_a_step_changes_label_name_and_every_use(language: str) -> None:
    start = api.write(_flow([("a", "b", ""), ("b", "a", "again")], "ab"), language)
    done = api.rename(start["code"], language, "b", "Pay now?", start["flow"])
    nodes = {n["id"]: n for n in done["flow"]["nodes"]}
    assert set(nodes) == {"a", "pay_now"}
    assert nodes["pay_now"]["label"] == "Pay now?"
    assert nodes["pay_now"]["bbox"] == [200, 0, 120, 60]
    assert _arrows(done["flow"]) == {("a", "pay_now", ""), ("pay_now", "a", "again")}


def _png(transparent: bool) -> bytes:
    image = np.zeros((300, 240, 4), np.uint8)
    if not transparent:
        image[:] = 255
    ink = (0, 0, 0, 255)
    cv2.rectangle(image, (60, 30), (180, 90), ink, 2)
    cv2.rectangle(image, (60, 200), (180, 260), ink, 2)
    cv2.line(image, (120, 90), (120, 192), ink, 2)
    cv2.fillPoly(image, [np.array([(120, 200), (114, 189), (126, 189)])], ink)
    return cv2.imencode(".png", image)[1].tobytes()


@pytest.mark.parametrize("transparent", [False, True])
def test_picture_to_flow(transparent: bool) -> None:
    found = api.detect(_png(transparent))
    top, bottom = sorted(found["flow"]["nodes"], key=lambda n: n["bbox"][1])
    assert [(e["from"], e["to"]) for e in found["flow"]["edges"]] == [(top["id"], bottom["id"])]
    assert found["size"] == [240, 300]


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_unreadable_picture_is_explained(data: bytes) -> None:
    with pytest.raises(api.RequestError, match="not an image"):
        api.detect(data)
