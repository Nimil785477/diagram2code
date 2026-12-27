"""Generated code is run and does what the chart says, and the test notices when it does not."""

from __future__ import annotations

import random
import shutil

import pytest

from diagram2code.check_code import check_code, main, questions, walk
from diagram2code.web import api
from diagram2code.web.flow import mark_forks
from diagram2code.web.write_code import write_code

LANGUAGES = [
    "python",
    pytest.param(
        "javascript",
        marks=pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed"),
    ),
    "mermaid",
]


def _flow(arrows: str, **shapes: str) -> dict:
    """ "a > b, b > c: yes" as a flow."""
    edges, ids = [], []
    for part in arrows.split(","):
        way, _, label = part.partition(":")
        a, b = (name.strip() for name in way.split(">"))
        ids += [name for name in (a, b) if name not in ids]
        edges.append({"from": a, "to": b, "label": label.strip()})
    nodes = [{"id": i, "label": i.title(), "bbox": [0, 90 * k, 120, 50]} for k, i in enumerate(ids)]
    for node in nodes:
        if node["id"] in shapes:
            node["shape"] = shapes[node["id"]]
    return mark_forks({"nodes": nodes, "edges": edges})


SHOP = "order > stock, stock > pack: Yes, stock > wait: No, wait > stock, pack > send"
SPLIT = "go > fork, fork > a, fork > b, a > join, b > c, c > join, join > done"


def test_a_walk_follows_answers_and_waits_at_a_join() -> None:
    shop = _flow(SHOP, stock="decision")
    assert questions(shop) == {"stock": ["Yes", "No"]}
    assert walk(shop, {"stock": "Yes"})[0] == ["order", "stock", "pack", "send"]
    assert walk(shop, {"stock": "No"}, 6)[0] == ["order", "stock", "wait", "stock", "wait", "stock"]
    split = _flow(SPLIT, fork="bar", join="bar")
    assert walk(split, {})[0] == ["go", "fork", "a", "b", "c", "join", "done"]


@pytest.mark.parametrize("language", LANGUAGES)
def test_generated_code_is_right(language: str) -> None:
    for flow in (_flow(SHOP, stock="decision"), _flow(SPLIT, fork="bar", join="bar")):
        report = check_code(flow, write_code(flow, language), language)
        assert report.is_right, report
        if language != "mermaid":
            assert report.walked == report.arrows


@pytest.mark.parametrize("language", LANGUAGES)
def test_generated_code_is_right_for_random_charts(language: str) -> None:
    rng = random.Random(7)
    for _ in range(25):
        count = rng.randint(2, 9)
        ids = [f"s{i}" for i in range(count)]
        pairs = {(ids[rng.randrange(i)], ids[i]) for i in range(1, count)}
        pairs |= {tuple(rng.sample(ids, 2)) for _ in range(rng.randint(0, 5))}
        labels = rng.random() < 0.6
        arrows = ", ".join(f"{a} > {b}" + (f": {a}{b}" if labels else "") for a, b in sorted(pairs))
        shapes = {i: rng.choice(["process", "decision", "bar", "data"]) for i in ids}
        flow = _flow(arrows, **shapes)
        report = check_code(flow, write_code(flow, language), language)
        assert report.is_right, (arrows, shapes, report)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("return pack", "return wait", "missing in the code"),
        ('== "Yes"', '!= "Yes"', "does Wait"),
        ("limit -= 1", "limit -= 50", "the code does stops"),
        ("step = step(ctx)", "step = step(ctx) or order", "should be stop"),
        ("return send", "return sent", "no such step"),
    ],
)
def test_broken_code_is_noticed(old: str, new: str, message: str) -> None:
    flow = _flow(SHOP, stock="decision")
    code = write_code(flow, "python")
    assert old in code
    report = check_code(flow, code.replace(old, new, 1), "python")
    assert not report.is_right
    assert message in " ".join(report.problems)


def test_a_fork_that_takes_one_branch_is_noticed() -> None:
    flow = _flow(SPLIT, fork="bar", join="bar")
    code = write_code(flow, "python").replace("return [a, b]", "return a")
    assert any("Fork to B is missing" in p for p in check_code(flow, code, "python").problems)
    code = write_code(flow, "python").replace("{join: 2}", "{}")
    assert any("After" in p for p in check_code(flow, code, "python").problems)


def test_the_branches_of_a_fork_may_start_in_any_order() -> None:
    flow = _flow(SPLIT, fork="bar", join="bar")
    code = write_code(flow, "python").replace("return [a, b]", "return [b, a]")
    assert check_code(flow, code, "python").is_right


def test_steps_may_have_other_names() -> None:
    flow = _flow(SHOP, stock="decision")
    code = write_code(flow, "python").replace("send", "ship").replace("Send", "Ship")
    assert check_code(flow, code, "python").is_right


def test_command_line(tmp_path, capsys) -> None:
    flow = _flow(SHOP, stock="decision")
    chart, code = tmp_path / "chart.mmd", tmp_path / "flow.py"
    chart.write_text(write_code(flow, "mermaid"), encoding="utf-8")
    code.write_text(write_code(flow, "python"), encoding="utf-8")
    assert main([str(chart), "--code", str(code)]) == 0
    assert "matches the flowchart" in capsys.readouterr().out
    code.write_text(code.read_text("utf-8").replace("return stock", "return pack"), "utf-8")
    assert main([str(chart), "--code", str(code)]) == 1
    assert "differs from the flowchart" in capsys.readouterr().out


def test_the_app_does_not_run_code_that_is_not_its_own(tmp_path) -> None:
    flow = _flow(SHOP, stock="decision")
    written = api.write(flow, "python")
    found = api.check(written["code"], "python", written["flow"])
    assert found["right"] and "2 runs took every arrow" in found["message"]
    trace = tmp_path / "ran"
    code = written["code"] + f"\nopen({str(trace)!r}, 'w').close()\n"
    found = api.check(code, "python", written["flow"])
    assert found["right"] and "not run" in found["message"]
    assert not trace.exists()
