# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Turn a flow into code. Every step is a function that returns the next step."""

from __future__ import annotations

import json

from .flow import Flow, joins, reading_order, starts
from .look import write_arrow, write_chart, write_frames, write_node, write_note
from .mermaid import write_mermaid

LANGUAGES = {"python": "Python", "javascript": "JavaScript", "mermaid": "Mermaid"}


def write_code(flow: Flow, language: str) -> str:
    writer = {"python": _python, "javascript": _javascript, "mermaid": write_mermaid}.get(language)
    if writer is None:
        raise ValueError(f"Unknown language: {language}")
    return writer(flow)


def _ways_out(flow: Flow, node_id: str) -> list[tuple[str, str, str]]:
    """(next step, text beside the arrow, comment with its text and look)."""
    return [
        (e["to"], e.get("label") or "", _one_line(write_arrow(e)))
        for e in flow["edges"]
        if e["from"] == node_id
    ]


def _note(note: str, label: str, sign: str) -> str:
    """The comment after a return in a branch. Its condition already says the label."""
    note = note[len(_one_line(label)) :].strip()
    return f"  {sign} {note}" if note else ""


def _above(flow: Flow, node: dict, is_choice: bool) -> list[str]:
    """The comments above a step: its note and its look."""
    return [text for text in (write_note(node), write_node(node, is_choice)) if text]


def _runs_together(flow: Flow) -> bool:
    """True if several branches can be open at the same time."""
    return bool(joins(flow)) or any(node.get("every") for node in flow["nodes"])


def _every(ways: list[tuple[str, str, str]], sign: str) -> list[str]:
    """All next steps of a fork as a list, one per line if there is something to say about them."""
    if not any(note for _, _, note in ways):
        return [f"[{', '.join(target for target, _, _ in ways)}]"]
    lines = [f"    {target}," + (f"  {sign} {note}" if note else "") for target, _, note in ways]
    return ["[", *lines, "]"]


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _python(flow: Flow) -> str:
    nodes = {node["id"]: node for node in flow["nodes"]}
    out = ["# Each step does its work, then returns the next step."]
    chart = [text for text in (write_chart(flow), *write_frames(flow)) if text]
    out += [*(f"# {text}" for text in chart), ""]
    for name in reading_order(flow):
        label = _one_line(nodes[name]["label"]).replace("\\", "/").replace('"', "'")
        ways = _ways_out(flow, name)
        together = nodes[name].get("every") and len(ways) > 1
        *choices, last = ways or [("None", "", "")]
        above = [f"# {text}" for text in _above(flow, nodes[name], bool(choices) and not together)]
        out += ["", *above, f"def {name}(ctx):", f'    """{label}"""']
        if together:
            first, *rest = _every(ways, "#")
            out += [f"    return {first}", *(f"    {line}" for line in rest), ""]
            continue
        for target, why, note in choices:
            out.append(
                f'    if ctx.get("{name}") == {json.dumps(why or target, ensure_ascii=False)}:'
            )
            out.append(f"        return {target}" + _note(note, why, "#"))
        out.append(f"    return {last[0]}" + (f"  # {last[2]}" if last[2] else ""))
        out.append("")
    if _runs_together(flow):
        return "\n".join([*out, *_python_together(flow)])
    out += [
        "",
        f"START = [{', '.join(starts(flow))}]",
        "",
        "",
        "def run(ctx=None, limit=1000):",
        "    ctx = {} if ctx is None else ctx",
        "    for step in START:",
        "        while step is not None and limit > 0:",
        "            print(step.__doc__ or step.__name__)",
        "            step = step(ctx)",
        "            limit -= 1  # a loop in the diagram must not run forever",
        "    return ctx",
        "",
        "",
        'if __name__ == "__main__":',
        "    run()",
        "",
    ]
    return "\n".join(out)


def _python_together(flow: Flow) -> list[str]:
    """The end of the program for a chart with branches that run side by side."""
    waits = ", ".join(f"{name}: {count}" for name, count in joins(flow).items())
    return [
        "",
        f"START = [{', '.join(starts(flow))}]",
        f"WAIT = {{{waits}}}  # arrows that must arrive before a join goes on",
        "",
        "",
        "def run(ctx=None, limit=1000):",
        "    ctx = {} if ctx is None else ctx",
        "    ready, arrived = list(START), {}",
        "    while (ready or arrived) and limit > 0:",
        "        if not ready:  # the other branches of this join were never started",
        "            ready.append(next(iter(arrived)))",
        "        step = ready.pop(0)",
        "        arrived.pop(step, None)",
        "        print(step.__doc__ or step.__name__)",
        "        after = step(ctx)",
        "        limit -= 1  # a loop in the diagram must not run forever",
        "        for item in after if isinstance(after, list) else [after]:",
        "            if item is not None:",
        "                arrived[item] = arrived.get(item, 0) + 1",
        "                if arrived[item] >= WAIT.get(item, 1):",
        "                    del arrived[item]",
        "                    ready.append(item)",
        "    return ctx",
        "",
        "",
        'if __name__ == "__main__":',
        "    run()",
        "",
    ]


def _javascript_together(flow: Flow) -> list[str]:
    waits = ", ".join(f"[{name}, {count}]" for name, count in joins(flow).items())
    return [
        "",
        f"const START = [{', '.join(starts(flow))}];",
        f"const WAIT = new Map([{waits}]); // arrows that must arrive before a join goes on",
        "",
        "function run(ctx = {}, limit = 1000) {",
        "  const ready = [...START];",
        "  const arrived = new Map();",
        "  while ((ready.length || arrived.size) && limit-- > 0) { // a loop must not run forever",
        "    // Without a ready step, the other branches of a join were never started.",
        "    const step = ready.shift() || arrived.keys().next().value;",
        "    arrived.delete(step);",
        "    console.log(step.name);",
        "    for (const item of [step(ctx)].flat()) {",
        "      if (!item) continue;",
        "      arrived.set(item, (arrived.get(item) || 0) + 1);",
        "      if (arrived.get(item) >= (WAIT.get(item) || 1)) {",
        "        arrived.delete(item);",
        "        ready.push(item);",
        "      }",
        "    }",
        "  }",
        "  return ctx;",
        "}",
        "",
        "run();",
        "",
    ]


def _javascript(flow: Flow) -> str:
    nodes = {node["id"]: node for node in flow["nodes"]}
    out = ["// Each step does its work, then returns the next step."]
    out += [f"// {text}" for text in (write_chart(flow), *write_frames(flow)) if text]
    for name in reading_order(flow):
        label = _one_line(nodes[name]["label"]).replace("*/", "")
        ways = _ways_out(flow, name)
        together = nodes[name].get("every") and len(ways) > 1
        *choices, last = ways or [("null", "", "")]
        above = _above(flow, nodes[name], bool(choices) and not together)
        out += ["", *(f"// {text}" for text in above)]
        out += [f"/** {label} */", f"function {name}(ctx) {{"]
        if together:
            lines = [line.replace(",  //", ", //") for line in _every(ways, "//")]
            first, *rest = [line.replace("    ", "  ", 1) for line in lines]
            rest = [f"  {line}" for line in rest]
            out += [f"  return {first}", *rest] if rest else [f"  return {first}"]
            out[-1] += ";"
            out.append("}")
            continue
        for target, why, note in choices:
            out.append(f"  if (ctx.{name} === {json.dumps(why or target, ensure_ascii=False)}) {{")
            out.append(f"    return {target};" + _note(note, why, "//")[1:])
            out.append("  }")
        out.append(f"  return {last[0]};" + (f" // {last[2]}" if last[2] else ""))
        out.append("}")
    if _runs_together(flow):
        return "\n".join([*out, *_javascript_together(flow)])
    out += [
        "",
        f"const START = [{', '.join(starts(flow))}];",
        "",
        "function run(ctx = {}, limit = 1000) {",
        "  for (let step of START) {",
        "    while (step && limit-- > 0) { // a loop in the diagram must not run forever",
        "      console.log(step.name);",
        "      step = step(ctx);",
        "    }",
        "  }",
        "  return ctx;",
        "}",
        "",
        "run();",
        "",
    ]
    return "\n".join(out)
