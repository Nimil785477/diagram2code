"""Deleting parts of a diagram, and the box that edits them."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from diagram2code.web import api
from diagram2code.web.flow import starts

STATIC = Path(api.__file__).parent / "static"
LANGUAGES = ("python", "javascript", "mermaid")


def _flow() -> dict:
    """order, stock, pack and send in a line, one arrow back, and a frame around two steps."""
    names = ("order", "stock", "pack", "send")
    nodes = [
        {"id": name, "label": name.title(), "bbox": [60, 20 + 100 * i, 140, 50]}
        for i, name in enumerate(names)
    ]
    edges = [
        {"from": "order", "to": "stock", "label": ""},
        {"from": "stock", "to": "pack", "label": "Yes", "path": [[130, 170], [130, 220]]},
        {"from": "stock", "to": "order", "label": "No"},
        {"from": "pack", "to": "send", "label": "", "path": [[130, 270], [130, 320]]},
    ]
    frame = {"kind": "group", "label": "Shop", "steps": ["pack", "send"]}
    return {"nodes": nodes, "edges": edges, "frames": [{**frame, "bbox": [40, 200, 180, 200]}]}


def _arrows(flow: dict) -> dict[tuple[str, str], str]:
    return {(e["from"], e["to"]): e["label"] for e in flow["edges"]}


@pytest.mark.parametrize("language", LANGUAGES)
def test_a_step_in_a_line_leaves_the_line_whole(language: str) -> None:
    written = api.write(_flow(), language)
    done = api.remove(written["code"], language, "pack", written["flow"])
    assert done["joined"] == ["stock", "send"]
    arrows = {("order", "stock"): "", ("stock", "send"): "Yes", ("stock", "order"): "No"}
    assert _arrows(done["flow"]) == arrows
    way = next(e for e in done["flow"]["edges"] if e["to"] == "send")
    assert way["path"][0] == [130, 170] and way["path"][-1] == [130, 320]
    assert done["flow"]["frames"][0]["steps"] == ["send"]
    places = {n["id"]: n["bbox"] for n in done["flow"]["nodes"]}
    assert places == {n["id"]: n["bbox"] for n in written["flow"]["nodes"] if n["id"] != "pack"}


@pytest.mark.parametrize("language", LANGUAGES)
def test_an_arrow_can_be_deleted_and_a_decision_stays_one(language: str) -> None:
    written = api.write(_flow(), language)
    done = api.remove(written["code"], language, ["stock", "order"], written["flow"])
    assert set(_arrows(done["flow"])) == {("order", "stock"), ("stock", "pack"), ("pack", "send")}
    assert next(n for n in done["flow"]["nodes"] if n["id"] == "stock")["shape"] == "decision"


@pytest.mark.parametrize("language", LANGUAGES)
def test_a_frame_can_be_deleted_without_its_steps(language: str) -> None:
    written = api.write(_flow(), language)
    done = api.remove(written["code"], language, {"frame": 0}, written["flow"])
    assert not done["flow"].get("frames")
    assert _arrows(done["flow"]) == _arrows(written["flow"])


@pytest.mark.parametrize(
    ("language", "own"),
    [("python", '    ctx["count"] = 1  # pack'), ("javascript", "  ctx.count = 1; // pack")],
)
@pytest.mark.parametrize("target", ["pack", "order", ["stock", "order"], {"frame": 0}])
def test_code_of_your_own_stays_when_something_else_is_deleted(language, own, target) -> None:
    written = api.write(_flow(), language)
    head = re.compile(r'(def send\(ctx\):\n    """Send"""\n|function send\(ctx\) \{\n)')
    code = head.sub(lambda found: found[1] + own + "\n", written["code"])
    assert own in code
    done = api.remove(code, language, target, written["flow"])
    assert own in done["code"]
    gone = {target} if isinstance(target, str) else set()
    assert {n["id"] for n in done["flow"]["nodes"]} == {"order", "stock", "pack", "send"} - gone
    if isinstance(target, list):
        assert tuple(target) not in _arrows(done["flow"])
        assert "decision" in done["code"]
    if language == "python":
        scope = {"__name__": "chart"}
        exec(done["code"], scope)  # what a person would run
        assert [step.__name__ for step in scope["START"]] == starts(done["flow"])


def test_what_cannot_be_deleted_is_explained() -> None:
    one = api.read("flowchart TD\n  a[Only]\n", "mermaid")["flow"]
    with pytest.raises(api.RequestError, match="only step"):
        api.remove("flowchart TD\n  a[Only]\n", "mermaid", "a", one)
    written = api.write(_flow(), "python")
    for target in ("nobody", ["send", "order"], {"frame": 7}):
        with pytest.raises(api.RequestError, match="no longer in the code"):
            api.remove(written["code"], "python", target, written["flow"])


def test_the_edit_box_has_everything_and_changes_only_the_code() -> None:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    box = page.split('id="editor"')[1].split('id="taught"')[0]
    for part in ("shape", "fill", "stroke", "text", "words", "labels", "remove", "turn"):
        assert f'id="{part}"' in box, part
    for button in re.findall(r"<button\b[^>]*>", box):
        assert "title=" in button or "doubt" in button, button
    script = (STATIC / "edit.js").read_text(encoding="utf-8") + (STATIC / "color.js").read_text(
        encoding="utf-8"
    )
    assert "innerHTML" not in script and "fetch(" not in script
    for menu in re.findall(r'popovertarget="([\w-]+)"', page):
        assert f'id="{menu}"' in page
