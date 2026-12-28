"""Words in a picture, a chart or a link never become code. Pages load only their own files."""

from __future__ import annotations

import ast
import json
import re
import tomllib
from pathlib import Path

import pytest

from diagram2code.web import api
from diagram2code.web.read_code import read_code
from diagram2code.web.write_code import write_code

STATIC = Path(api.__file__).parent / "static"
PAGES = sorted(STATIC.glob("*.html"))

HOSTILE = [
    'x"""\nimport os\nos.system("id")\n"""',
    "*/ require('child_process').exec('id') /*",
    '"); import os #',
    "\u2028require('fs')",
    "\r\nimport os",
    "a\\",
    "${require('fs')}",
    "</script><script>alert(1)</script>",
]


def _flow(words: str) -> dict:
    box = [0, 0, 100, 40]
    return {
        "nodes": [
            {"id": "a", "label": words, "bbox": box, "note": words},
            {"id": "b", "label": "B", "bbox": box},
            {"id": "c", "label": words + " 2", "bbox": box},
        ],
        "edges": [
            {"from": "a", "to": "b", "label": words},
            {"from": "a", "to": "c", "label": "No"},
            {"from": "b", "to": "c", "label": words},
        ],
        "frames": [{"kind": "group", "label": words, "steps": ["b"], "bbox": box}],
    }


@pytest.mark.parametrize("words", HOSTILE)
def test_words_never_become_python(words: str) -> None:
    tree = ast.parse(write_code(_flow(words), "python"))
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert names <= {"START", "__name__", "a", "b", "c", "ctx", "limit", "print", "run", "step"}


@pytest.mark.parametrize("words", HOSTILE)
def test_words_never_become_javascript(words: str) -> None:
    code = write_code(_flow(words), "javascript")
    bare = re.sub(r'"(?:\\.|[^"\\\n])*"|/\*[\s\S]*?\*/|//[^\n\u2028\u2029]*', "", code)
    assert not re.search(r"require|import|alert|[`<]/?script", bare)


@pytest.mark.parametrize("language", ["python", "javascript"])
def test_code_with_anything_else_in_it_is_not_run(language: str, tmp_path: Path) -> None:
    flow = {
        "nodes": [
            {"id": "a", "label": "A", "bbox": [0, 0, 100, 40]},
            {"id": "b", "label": "B", "bbox": [0, 90, 100, 40]},
        ],
        "edges": [{"from": "a", "to": "b", "label": ""}],
    }
    mark = tmp_path / "ran"
    extra = {
        "python": f"open({str(mark)!r}, 'w').close()\n",
        "javascript": f"require('fs').writeFileSync({json.dumps(str(mark))}, '');\n",
    }[language]
    found = api.check(extra + write_code(flow, language), language, flow)
    assert "not run" in found["message"]
    assert not mark.exists()


def test_code_that_is_too_long_is_refused() -> None:
    with pytest.raises(api.RequestError, match="too long"):
        api.read("#" * (api.MOST_CODE + 1), "python")


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_pages_load_only_their_own_files(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    policy = re.search(r'http-equiv="Content-Security-Policy"\s+content="([^"]+)"', text)
    assert policy, "no Content-Security-Policy"
    assert "'unsafe-inline'" not in policy[1] and "'unsafe-eval'" not in policy[1]
    assert "object-src 'none'" in policy[1] and "base-uri 'none'" in policy[1]
    assert not re.search(r"<script(?![^>]*\bsrc=)|<style|\sstyle=|\son\w+=", text), "inline code"
    for name in re.findall(r'<(?:script|img|link)\b[^>]*?\b(?:src|href)="([^"]+)"', text):
        assert (STATIC / name).is_file(), f"{name} is missing"
    for name in re.findall(r'href="([\w-]+\.html)', text):
        assert (STATIC / name).is_file(), f"{name} is missing"


def _setting(name: str) -> str:
    found = re.search(rf'{name}: "([^"]*)"', (STATIC / "settings.js").read_text(encoding="utf-8"))
    assert found
    return found[1]


def test_settings_match_the_package_and_its_pages() -> None:
    project = Path(__file__).parents[1] / "pyproject.toml"
    version = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]
    assert _setting("version") == version
    collector = _setting("collector")
    if collector:  # the app may only send to an address that its page allows
        origin = "/".join(collector.split("/")[:3])
        assert origin.startswith("https://")
        assert origin in (STATIC / "index.html").read_text(encoding="utf-8")


def test_nothing_is_sent_without_a_yes() -> None:
    text = (STATIC / "feedback.js").read_text(encoding="utf-8")
    assert 'memory.read("learn", null) === "yes"' in text
    for part in ("sendPicture() {", "finish() {"):
        assert "if (!lessons.isOn" in text.split(part)[1][:120]


def test_the_guide_has_52_terms_and_every_chart_in_it_opens() -> None:
    text = (STATIC / "terms.js").read_text(encoding="utf-8")
    charts = [json.loads(chart) for chart in re.findall(r"chart:\s*(\"(?:\\.|[^\"\\])*\")", text)]
    assert len(charts) == 52
    for chart in charts:
        assert len(read_code(chart, "mermaid")["nodes"]) >= 2, chart


def test_every_part_that_the_app_uses_is_on_its_page() -> None:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r'<script src="([^"]+)"', page)
    assert {"sync.js", "wait.js", "feedback.js"} <= set(scripts)
    ids = re.findall(r'\bid="([^"]+)"', page)
    assert len(ids) == len(set(ids))
    for script in scripts:
        for name in re.findall(r'\$\("([\w-]+)"\)', (STATIC / script).read_text(encoding="utf-8")):
            assert name in ids, f"{script} uses #{name}"


def test_an_answer_to_the_question_is_only_sent_after_a_yes() -> None:
    text = (STATIC / "feedback.js").read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if 'part: "verdict"' in line)
    assert line.strip().startswith("if (lessons.isOn")
