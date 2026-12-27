"""Turn a flow into code. Every step is a function that returns the next step."""

from __future__ import annotations

import json

from .flow import Flow, reading_order, starts
from .mermaid import write_mermaid

LANGUAGES = {"python": "Python", "javascript": "JavaScript", "mermaid": "Mermaid"}


def write_code(flow: Flow, language: str) -> str:
    writer = {"python": _python, "javascript": _javascript, "mermaid": write_mermaid}.get(language)
    if writer is None:
        raise ValueError(f"Unknown language: {language}")
    return writer(flow)


def _ways_out(flow: Flow, node_id: str) -> list[tuple[str, str]]:
    return [(e["to"], e.get("label") or "") for e in flow["edges"] if e["from"] == node_id]


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _python(flow: Flow) -> str:
    nodes = {node["id"]: node for node in flow["nodes"]}
    out = ["# Each step does its work, then returns the next step.", ""]
    for name in reading_order(flow):
        label = _one_line(nodes[name]["label"]).replace("\\", "/").replace('"', "'")
        out += ["", f"def {name}(ctx):", f'    """{label}"""']
        *choices, last = _ways_out(flow, name) or [("None", "")]
        for target, why in choices:
            out.append(f'    if ctx.get("{name}") == {json.dumps(why or target)}:')
            out.append(f"        return {target}")
        out.append(f"    return {last[0]}" + (f"  # {_one_line(last[1])}" if last[1] else ""))
        out.append("")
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


def _javascript(flow: Flow) -> str:
    nodes = {node["id"]: node for node in flow["nodes"]}
    out = ["// Each step does its work, then returns the next step."]
    for name in reading_order(flow):
        label = _one_line(nodes[name]["label"]).replace("*/", "")
        out += ["", f"/** {label} */", f"function {name}(ctx) {{"]
        *choices, last = _ways_out(flow, name) or [("null", "")]
        for target, why in choices:
            out.append(f"  if (ctx.{name} === {json.dumps(why or target)}) {{")
            out.append(f"    return {target};")
            out.append("  }")
        out.append(f"  return {last[0]};" + (f" // {_one_line(last[1])}" if last[1] else ""))
        out.append("}")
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
