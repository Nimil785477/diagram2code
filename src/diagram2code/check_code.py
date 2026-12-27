# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""
Test that code does what a flowchart says.

The code is run, not read. Every question in the chart is answered in every way, and after each
run the steps that were taken are compared with a walk through the chart itself. The walk below
knows nothing of how code is written, so a mistake in the code generator cannot hide in it.

Mermaid does not run. It is read back, and its arrows are compared with the chart.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

from diagram2code.web.flow import BARS, Flow, reading_order
from diagram2code.web.read_code import CodeError, read_code

MOST_RUNS = 400  # different sets of answers to try. Larger charts get a random choice
_LONGEST = 200  # steps in one run, for charts that loop forever
_PATIENCE = 60  # seconds for all runs together

Answers = dict[str, str]


class CannotRunError(RuntimeError):
    """The language is not installed on this computer."""


@dataclass
class Report:
    """What a test found. `problems` is empty if the code does what the chart says."""

    language: str
    steps: int
    arrows: int
    runs: int = 0
    walked: int = 0  # arrows that at least one run went along
    problems: list[str] = field(default_factory=list)

    @property
    def is_right(self) -> bool:
        return not self.problems

    def __str__(self) -> str:
        what = f"{self.steps} steps, {self.arrows} arrows"
        if self.runs:
            what += f", {self.runs} runs along {self.walked} arrows"
        if self.is_right:
            return f"{self.language}: the code matches the flowchart ({what})"
        lines = [f"{self.language}: the code differs from the flowchart ({what})"]
        return "\n".join([*lines, *(f"  - {problem}" for problem in self.problems)])


# -- The chart -------------------------------------------------------------------------------


def _ways(flow: Flow) -> dict[str, list[dict]]:
    ways: dict[str, list[dict]] = {node["id"]: [] for node in flow["nodes"]}
    for edge in flow["edges"]:
        ways[edge["from"]].append(edge)
    return ways


def _is_fork(node: dict) -> bool:
    return bool(node.get("every")) or node.get("shape") in BARS


def answer_to(edge: dict) -> str:
    """What to answer to go along an arrow: its text, or where it leads."""
    return " ".join((edge.get("label") or "").split()) or edge["to"]


def questions(flow: Flow) -> dict[str, list[str]]:
    """{step: possible answers} for every step where the chart asks which way to go."""
    ways = _ways(flow)
    return {
        node["id"]: [answer_to(edge) for edge in ways[node["id"]]]
        for node in flow["nodes"]
        if len(ways[node["id"]]) > 1 and not _is_fork(node)
    }


def walk(
    flow: Flow, answers: Answers, limit: int = _LONGEST
) -> tuple[list[str], set[tuple[str, str]]]:
    """
    The steps a person takes who follows the chart and always gives the same answers.

    All branches of a fork are followed, step by step in turn. A join waits for all of its arrows.
    If no other step is left to do, the missing ones will never come, and it goes on.
    Returns the steps in order, and the arrows that were followed.
    """
    ways, nodes = _ways(flow), {node["id"]: node for node in flow["nodes"]}
    into = Counter(edge["to"] for edge in flow["edges"])
    here, waiting = deque(first_steps(flow)), {}
    taken: list[str] = []
    along: set[tuple[str, str]] = set()
    while (here or waiting) and len(taken) < limit:
        if not here:
            step = next(iter(waiting))
            del waiting[step]
            here.append(step)
        step = here.popleft()
        waiting.pop(step, None)
        taken.append(step)
        out = ways[step]
        if len(out) > 1 and not _is_fork(nodes[step]):
            chosen = [edge for edge in out if answer_to(edge) == answers.get(step)]
            out = chosen[:1] or out[-1:]
        for edge in out:
            after = edge["to"]
            along.add((step, after))
            waiting[after] = waiting.get(after, 0) + 1
            is_join = nodes[after].get("shape") in BARS and into[after] > 1
            if waiting[after] >= (into[after] if is_join else 1):
                del waiting[after]
                here.append(after)
    return taken, along


def first_steps(flow: Flow) -> list[str]:
    """Steps no arrow leads to. In a chart that is all loops, the first step of each loop."""
    into = {edge["to"] for edge in flow["edges"] if edge["to"] != edge["from"]}
    ids = [node["id"] for node in flow["nodes"]]
    ways = _ways(flow)
    begin = [i for i in ids if i not in into]
    reached: set[str] = set()

    def reach(step: str) -> None:
        queue = [step]
        while queue:
            current = queue.pop()
            if current not in reached:
                reached.add(current)
                queue += [edge["to"] for edge in ways[current]]

    for step in begin:
        reach(step)
    for step in ids:
        if step not in reached:
            begin.append(step)
            reach(step)
    return [i for i in ids if i in set(begin)]


def _answer_sets(flow: Flow, seed: int = 0) -> list[Answers]:
    """Every combination of answers, or many different ones if there are too many."""
    asked = questions(flow)
    total = 1
    for answers in asked.values():
        total *= len(answers)
    if total <= MOST_RUNS:
        return [dict(zip(asked, chosen, strict=True)) for chosen in product(*asked.values())]
    rng = random.Random(seed)
    sets = [
        {step: answers[min(turn, len(answers) - 1)] for step, answers in asked.items()}
        for turn in range(max(len(answers) for answers in asked.values()))
    ]
    for step, answers in asked.items():  # every way out at least once
        sets += [{**{s: rng.choice(a) for s, a in asked.items()}, step: way} for way in answers]
    while len(sets) < MOST_RUNS:
        sets.append({s: rng.choice(a) for s, a in asked.items()})
    return sets


# -- The code --------------------------------------------------------------------------------

_PYTHON = """
import contextlib, inspect, io, json, sys
source, plans = json.load(sys.stdin)
space = {"__name__": "flow"}
out = []
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(source, "flow.py", "exec"), space)
    taken = []
    def watched(step):
        def call(ctx):
            taken.append(step.__name__)
            return step(ctx)
        call.__name__, call.__doc__ = step.__name__, step.__doc__
        return call
    for name, value in list(space.items()):
        if inspect.isfunction(value) and name != "run":
            if list(inspect.signature(value).parameters)[:1] == ["ctx"]:
                space[name] = watched(value)
    # Lists such as START were filled before the steps were watched.
    swap = lambda item: space.get(getattr(item, "__name__", ""), item)
    space["START"] = [swap(item) for item in space.get("START", [])]
    if "WAIT" in space:
        space["WAIT"] = {swap(item): count for item, count in space["WAIT"].items()}
    for ctx, limit in plans:
        taken.clear()
        space["run"](ctx, limit)
        out.append(list(taken))
json.dump(out, sys.stdout)
"""

_JAVASCRIPT = """
const [source, plans] = JSON.parse(require("fs").readFileSync(0, "utf8"));
const print = console.log;
console.log = () => {};
const names = JSON.parse(process.argv[2]);
// Names of steps are read when they are used, so putting a watched one there is enough.
const watch = names.map((n) => `{ const step = ${n}; ${n} = Object.defineProperty(
  (ctx) => { taken.push("${n}"); return step(ctx); }, "name", { value: "${n}" }); }`).join("\\n");
const swap = `
  START.splice(0, START.length, ...START.map((s) => ({ ${names.join(", ")} })[s.name] || s));
  if (typeof WAIT !== "undefined") {
    const waits = [...WAIT].map(([s, n]) => [({ ${names.join(", ")} })[s.name] || s, n]);
    WAIT.clear();
    waits.forEach(([s, n]) => WAIT.set(s, n));
  }`;
const steps = source.replace(/^const (\\w+)(?=\\s*=\\s*(?:async\\s*)?\\()/gm, "let $1");
const body = `${steps}\\n;${watch}\\n${swap}
  return plans.map(([ctx, limit]) => { taken.length = 0; run(ctx, limit); return [...taken]; });`;
const taken = [];
print(JSON.stringify(new Function("plans", "taken", body)(plans, taken)));
"""


def run_code(code: str, language: str, plans: list[Answers], steps: list[str]) -> list[list[str]]:
    """The steps the code takes for every set of answers. The code runs in a process of its own."""
    if language == "python":
        command = [sys.executable, "-I", "-c", _PYTHON]
    elif language == "javascript":
        if sys.platform == "emscripten":
            raise CannotRunError("JavaScript is run by the installed app only.")
        node = shutil.which("node")
        if node is None:
            raise CannotRunError("Install Node.js to test JavaScript.")
        command = [node]
    else:
        raise CannotRunError(f"{language} does not run.")
    # The code counts down before every step, so it gets the same limit as the walk.
    given = json.dumps([code, [[plan, _LONGEST] for plan in plans]])
    if sys.platform == "emscripten":
        return _run_in_browser(given)
    with tempfile.TemporaryDirectory() as folder:
        if language == "javascript":
            script = Path(folder) / "watch.js"
            script.write_text(_JAVASCRIPT, encoding="utf-8")
            command += [str(script), json.dumps(steps)]
        done = subprocess.run(
            command,
            input=given.encode(),
            capture_output=True,
            timeout=_PATIENCE,
            cwd=folder,
            check=False,
        )
    if done.returncode:
        lines = [line for line in done.stderr.decode(errors="replace").splitlines() if line.strip()]
        shown = next((line for line in reversed(lines) if "Error" in line), (lines or ["?"])[-1])
        raise RuntimeError(shown.strip()[:200])
    return json.loads(done.stdout)


def _run_in_browser(given: str) -> list[list[str]]:
    """The same for Python in a browser, where there are no processes and the page is the cage."""
    keyboard, screen = sys.stdin, sys.stdout
    sys.stdin, sys.stdout = io.StringIO(given), io.StringIO()
    try:
        exec(_PYTHON, {})
        return json.loads(sys.stdout.getvalue())
    except Exception as error:
        raise RuntimeError(f"{type(error).__name__}: {error}"[:200]) from error
    finally:
        sys.stdin, sys.stdout = keyboard, screen


# -- The test --------------------------------------------------------------------------------


def compare(flow: Flow, code: str, language: str) -> Report:
    """Compare the steps and arrows in code with a chart, without running it."""
    report = Report(language, len(flow["nodes"]), len(flow["edges"]))
    try:
        found = read_code(code, language)
    except CodeError as error:
        report.problems.append(f"Line {error.line}: {error}")
        return report
    report.problems += _differences(_with_names_of(flow, found), found)
    return report


def check_code(flow: Flow, code: str, language: str) -> Report:
    """Compare code with the chart it was made from, or is meant to follow, and run it."""
    report = compare(flow, code, language)
    if language == "mermaid":
        return report
    try:
        found = read_code(code, language)
    except CodeError:
        return report
    flow = _with_names_of(flow, found)
    if _ids(found) != _ids(flow):
        return report
    flow = _in_order_of(flow, found)

    plans = _answer_sets(flow)
    try:
        runs = run_code(code, language, plans, [node["id"] for node in flow["nodes"]])
    except CannotRunError:
        raise
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        report.problems.append(f"The code stops with an error: {error}")
        return report
    report.runs = len(plans)
    names = {node["id"]: node["label"] for node in flow["nodes"]}
    walked, wrong = set(), 0
    for plan, taken in zip(plans, runs, strict=True):
        expected, along = walk(flow, plan)
        walked |= along
        if taken != expected and (wrong := wrong + 1) <= 3:
            report.problems.append(_where_they_part(expected, taken, plan, names))
    if wrong > 3:
        report.problems.append(f"{wrong - 3} more of the {len(plans)} runs differ.")
    report.walked = len(walked)
    missed = [e for e in flow["edges"] if (e["from"], e["to"]) not in walked]
    if missed and not wrong and len(plans) < MOST_RUNS:
        # Not a mistake in the code. A second arrow with the same text can never be chosen.
        for edge in missed:
            twins = [answer_to(e) for e in flow["edges"] if e["from"] == edge["from"]]
            if Counter(twins)[answer_to(edge)] > 1:
                report.problems.append(
                    f"Two arrows from {names[edge['from']]} say {answer_to(edge)!r}, so the way"
                    f" to {names[edge['to']]} is never taken. Give them different texts."
                )
    return report


def _with_names_of(flow: Flow, found: Flow) -> Flow:
    """The chart with the step names of the code, where only the names are different.

    Text in a picture is not always read the same way, and people rename steps.
    """
    ours, theirs = _ids(flow), _ids(found)
    left = [i for i in reading_order(flow) if i not in theirs]
    new = [i for i in reading_order(found) if i not in ours]
    if not left or len(left) != len(new):
        return flow
    names = dict(zip(left, new, strict=True))
    nodes = [{**node, "id": names.get(node["id"], node["id"])} for node in flow["nodes"]]
    edges = [{**e, **{k: names.get(e[k], e[k]) for k in ("from", "to")}} for e in flow["edges"]]
    return {**flow, "nodes": nodes, "edges": edges}


def _in_order_of(flow: Flow, found: Flow) -> Flow:
    """The chart with the branches of every fork in the order of the code.

    All of them are taken, so a chart does not say which one comes first.
    """
    place = {(e["from"], e["to"]): i for i, e in enumerate(found["edges"])}
    row = {node["id"]: i for i, node in enumerate(found["nodes"])}
    forks = {node["id"] for node in flow["nodes"] if _is_fork(node)}
    edges = [edge for edge in flow["edges"] if edge["from"] not in forks]
    branches = [edge for edge in flow["edges"] if edge["from"] in forks]
    branches.sort(key=lambda e: place.get((e["from"], e["to"]), len(place)))
    nodes = sorted(flow["nodes"], key=lambda node: row[node["id"]])
    return {**flow, "nodes": nodes, "edges": [*edges, *branches]}


def _ids(flow: Flow) -> set[str]:
    return {node["id"] for node in flow["nodes"]}


def _differences(flow: Flow, found: Flow) -> Iterator[str]:
    """Steps and arrows that only one of the two has, in words."""
    names = {node["id"]: node["label"] for node in [*found["nodes"], *flow["nodes"]]}
    for node_id in sorted(_ids(flow) - _ids(found)):
        yield f"The step {names[node_id]} is missing in the code."
    for node_id in sorted(_ids(found) - _ids(flow)):
        yield f"The code has a step that is not in the flowchart: {names[node_id]}."
    both = _ids(flow) & _ids(found)
    chart, code = (
        {(e["from"], e["to"]): answer_to(e) for e in f["edges"] if {e["from"], e["to"]} <= both}
        for f in (flow, found)
    )
    for a, b in sorted(chart.keys() - code.keys()):
        turned = " It points the other way." if (b, a) in code.keys() - chart.keys() else ""
        yield f"The arrow from {names[a]} to {names[b]} is missing in the code.{turned}"
    for a, b in sorted(code.keys() - chart.keys()):
        if (b, a) not in chart.keys() - code.keys():
            yield f"The code goes from {names[a]} to {names[b]}, but the flowchart does not."
    asked = questions(flow)
    for (a, b), text in sorted(chart.items()):
        if a in asked and (a, b) in code and code[(a, b)] != text:
            yield (
                f"The arrow from {names[a]} to {names[b]} says {text!r} in the flowchart"
                f" and {code[(a, b)]!r} in the code."
            )


def _where_they_part(
    expected: list[str], taken: list[str], plan: Answers, names: dict[str, str]
) -> str:
    at = next(
        (i for i, (a, b) in enumerate(zip(expected, taken, strict=False)) if a != b),
        min(len(expected), len(taken)),
    )
    before = names.get(expected[at - 1], "the start") if at else "the start"
    should = names.get(expected[at], expected[at]) if at < len(expected) else "stop"
    does = names.get(taken[at], taken[at]) if at < len(taken) else "stops"
    given = ", ".join(f"{names[k]}: {v}" for k, v in plan.items() if k in expected[:at])
    said = f" With the answers {given}," if given else ""
    return f"After {before}, the next step should be {should}.{said} the code does {does}.".replace(
        ". the", ". The"
    )


# -- Command line ----------------------------------------------------------------------------

_KINDS = {".py": "python", ".js": "javascript", ".mjs": "javascript", ".mmd": "mermaid"}


def _load(path: Path) -> Flow:
    """The chart in a picture, or in a file with code or Mermaid."""
    from diagram2code.web import api

    if path.suffix.lower() in _KINDS:
        return read_code(path.read_text(encoding="utf-8"), _KINDS[path.suffix.lower()])
    return api.detect(path.read_bytes())["flow"]


def main(argv: list[str] | None = None) -> int:
    from diagram2code.web.api import RequestError
    from diagram2code.web.write_code import LANGUAGES, write_code

    parser = argparse.ArgumentParser(
        prog="diagram2code check",
        description="Run the code of a flowchart and compare every way through it with the chart.",
    )
    parser.add_argument("chart", type=Path, help="A picture, or a chart as .mmd, .py or .js")
    parser.add_argument(
        "--code", type=Path, help="Code to test. Without it, code is written for every language."
    )
    args = parser.parse_args(argv)
    try:
        flow = _load(args.chart)
        if args.code:
            language = _KINDS.get(args.code.suffix.lower())
            if language is None:
                parser.error("--code must end in .py, .js or .mmd")
            sources = {language: args.code.read_text(encoding="utf-8")}
        else:
            sources = {language: write_code(flow, language) for language in LANGUAGES}
    except OSError as error:
        parser.error(f"Cannot read {error.filename}")
    except CodeError as error:
        parser.error(f"{args.chart}, line {error.line}: {error}")
    except RequestError as error:
        parser.error(str(error))
    is_right = True
    for language, code in sources.items():
        try:
            report = check_code(flow, code, language)
        except CannotRunError as error:
            print(f"{language}: not tested. {error}")
            is_right = is_right and not args.code
            continue
        print(report)
        is_right = is_right and report.is_right
    return 0 if is_right else 1
