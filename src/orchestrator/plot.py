"""Draw a pipeline as a self-contained HTML flow chart: ``orchestrator plot pipeline.yaml -o chart.html``.

Steps are stations on a track. Steps a model carries out and steps that are plain code have different
colours; loops, ``for_each`` and ``parallel`` blocks are drawn as sections of track. Clicking a step
shows everything about it (instruction, inputs, output type, checks, tools, model) and highlights the
steps it reads from and the steps that read it. The file has no external assets.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

from .expr import Expression
from .spec import (
    AgentStep,
    Binding,
    ExprCheck,
    ForEachStep,
    FunctionCheck,
    FunctionStep,
    LoopStep,
    ParallelStep,
    Pipeline,
    PipelineError,
    PipelineStep,
    ReviewCheck,
    StepBase,
    ToolStep,
    ValueStep,
    load_pipeline_file,
)
from .validate import validate


def plot_html(pipeline: Pipeline) -> str:
    """The whole HTML page for ``pipeline`` (validated first, so types are known)."""
    chart = _Chart()
    body = chart.pipeline(pipeline, prefix="", seen={_identity(pipeline)})
    _link_readers(chart.nodes)
    data = json.dumps(chart.nodes, ensure_ascii=False).replace("<", "\\u003c")  # inert in <script>
    title = escape(pipeline.name)
    return (_PAGE.replace("{{title}}", title).replace("{{body}}", body)
            .replace("{{data}}", data).replace("{{css}}", _asset("plot.css"))
            .replace("{{js}}", _asset("plot.js")))


def plot_file(path: str | Path, output: str | Path) -> Path:
    """Load the pipeline at ``path`` and write its chart to ``output``."""
    out = Path(output)
    out.write_text(plot_html(load_pipeline_file(path)), encoding="utf-8")
    return out


class _Chart:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}

    # ---------------------------------------------------------------- pipelines
    def pipeline(self, pipeline: Pipeline, prefix: str, seen: set[str]) -> str:
        types = {k: str(v) for k, v in validate(pipeline).items()}
        scope = {"steps": {s: prefix + s for s in _all_ids(pipeline.steps)}, "vars": {},
                 "inputs": prefix + "inputs", "types": types}
        start = prefix + "inputs"
        self.nodes[start] = {
            "title": "Inputs", "kind": "terminal", "reads": [],
            "sections": [["Inputs", [_input_row(name, spec) for name, spec in pipeline.inputs.items()],
                          "table"]]
            if pipeline.inputs else [["Inputs", "This pipeline takes no inputs.", "text"]],
        }
        end = prefix + "outputs"
        self.nodes[end] = {
            "title": "Outputs", "kind": "terminal",
            "reads": _reads([e for e in pipeline.outputs.values()], scope),
            "sections": [["Outputs", [[n, e.source, ""] for n, e in pipeline.outputs.items()], "table"]]
            if pipeline.outputs else [["Outputs", "This pipeline returns no outputs.", "text"]],
        }
        inputs = ", ".join(pipeline.inputs) or "no inputs"
        outputs = ", ".join(pipeline.outputs) or "no outputs"
        steps = "".join(self.step(s, scope, prefix, seen, pipeline) for s in pipeline.steps)
        return (
            f'<ol class="track">'
            f'<li>{_station(start, "terminal", "start", inputs)}</li>'
            f"{steps}"
            f'<li>{_station(end, "terminal", "end", outputs)}</li></ol>'
        )

    # ---------------------------------------------------------------- steps
    def step(self, step: StepBase, scope: dict[str, Any], prefix: str, seen: set[str],
             pipeline: Pipeline) -> str:
        key = prefix + step.id
        when = (f'<div class="when">only if <code>{escape(step.when.source)}</code></div>'
                if step.when else "")
        node: dict[str, Any] = {"title": step.id, "reads": [], "sections": []}
        self.nodes[key] = node
        if step.description:
            node["sections"].append(["What it does", step.description, "text"])
        exprs: list[Expression] = [step.when] if step.when else []

        if isinstance(step, AgentStep):
            node["kind"] = "agent"
            sub = f"model → {scope['types'].get(step.id, step.output)}"
            node["sections"] += [["Instruction", step.instruction.strip(), "pre"],
                                 _bindings("Inputs", step.inputs)]
            if step.system:
                node["sections"].append(["System prompt", step.system.strip(), "pre"])
            node["sections"].append(["Output type", str(step.output), "code"])
            node["sections"].append(["Model", step.model or "default", "text"])
            if step.tools:
                node["sections"].append(["Tools", ", ".join(step.tools), "text"])
            if step.check:
                node["sections"].append(["Checks", [_check(c) for c in step.check], "list"])
                node["sections"].append(["Attempts", f"up to {step.max_attempts} rounds of checks", "text"])
            exprs += _binding_exprs(step.inputs)
            for c in step.check:
                if isinstance(c, ExprCheck):
                    exprs.append(c.expr)
                elif isinstance(c, ReviewCheck | FunctionCheck):
                    exprs += _binding_exprs(c.inputs)
            badges = ([f"{len(step.check)} check{'s' if len(step.check) != 1 else ''}"] if step.check else [])
            badges += [f"tools: {', '.join(step.tools)}"] if step.tools else []
            html = _station(key, "agent", step.id, sub, badges)
        elif isinstance(step, ValueStep):
            node["kind"] = "code"
            node["sections"] += [["Expression", step.value.source, "code"],
                                 ["Type", scope["types"].get(step.id, "any"), "code"]]
            exprs.append(step.value)
            html = _station(key, "code", step.id, f"value → {scope['types'].get(step.id, 'any')}")
        elif isinstance(step, FunctionStep):
            node["kind"] = "code"
            node["sections"] += [["Function", step.function, "code"], _bindings("Inputs", step.inputs),
                                 ["Output type", scope["types"].get(step.id, "any"), "code"]]
            exprs += _binding_exprs(step.inputs)
            html = _station(key, "code", step.id, f"function {step.function.split(':')[-1]}")
        elif isinstance(step, ToolStep):
            node["kind"] = "code"
            node["sections"] += [["Tool", step.tool, "code"], _bindings("Arguments", step.args)]
            exprs += _binding_exprs(step.args)
            html = _station(key, "code", step.id, f"tool {step.tool}")
        elif isinstance(step, ForEachStep | LoopStep | ParallelStep):
            html = self.group(step, key, node, scope, prefix, seen, pipeline, exprs)
        elif isinstance(step, PipelineStep):
            node["kind"] = "pipeline"
            expression = step.pipeline.expression
            target = step.pipeline.literal if expression is None else expression.source
            node["sections"] += [["Pipeline", str(target), "code"], _bindings("Inputs", step.inputs)]
            exprs += _binding_exprs(step.inputs)
            if step.pipeline.expression is not None:
                exprs.append(step.pipeline.expression)
            html = _station(key, "pipeline", step.id, f"pipeline {target}" if step.pipeline.expression is None
                            else "pipeline written during the run")
            html += self.subpipeline(step, key, node, pipeline, seen)
        else:  # pragma: no cover - every step kind is handled above
            raise TypeError(f"cannot draw step kind {type(step).__name__}")
        if step.on_error == "null":
            node["sections"].append(["If it fails", "the run continues; its result is null and "
                                     f"$errors.{step.id} holds the error", "text"])
        if step.when:
            node["sections"].insert(0, ["Runs only if", step.when.source, "code"])
        node["reads"] = sorted(set(node["reads"]) | set(_reads(exprs, scope)) - {key})
        return f"<li>{when}{html}</li>"

    def group(self, step: ForEachStep | LoopStep | ParallelStep, key: str, node: dict[str, Any],
              scope: dict[str, Any], prefix: str, seen: set[str], pipeline: Pipeline,
              exprs: list[Expression]) -> str:
        if isinstance(step, ParallelStep):
            node["kind"] = "parallel"
            head = "at the same time"
            node["sections"].append(["Runs", f"{len(step.parallel)} steps at the same time; the result "
                                     "is an object with one field per step", "text"])
            lanes = "".join(f'<ol class="track lane">{self.step(s, scope, prefix, seen, pipeline)}</ol>'
                            for s in step.parallel)
            inner = f'<div class="lanes">{lanes}</div>'
        else:
            inner_scope = scope
            if isinstance(step, ForEachStep):
                node["kind"] = "foreach"
                head = f"for each {step.as_} in {step.for_each.source}"
                node["sections"] += [["Items", step.for_each.source, "code"],
                                     ["Each item is called", f"${step.as_}", "code"],
                                     ["At once", f"up to {step.max_parallel}", "text"]]
                exprs.append(step.for_each)
                inner_scope = {**scope, "vars": {**scope["vars"], step.as_: key}}
            else:
                node["kind"] = "loop"
                head = f"repeat until {step.until.source}"
                node["sections"] += [["Stops when", step.until.source, "code"],
                                     ["At most", f"{step.max_iterations} times, then "
                                      + ("fails" if step.on_exhausted == "fail" else "keeps the last result"),
                                      "text"]]
                exprs.append(step.until)
            if step.collect is not None:
                node["sections"].append(["Result", step.collect.source, "code"])
                exprs.append(step.collect)
            inner = '<ol class="track">' + "".join(
                self.step(s, inner_scope, prefix, seen, pipeline) for s in step.steps) + "</ol>"
        node["sections"].append(["Type", scope["types"].get(step.id, "any"), "code"])
        limit = (f", at most {step.max_iterations} times" if isinstance(step, LoopStep) else "")
        return (f'<section class="group {node["kind"]}">'
                f'<button class="group-head" data-node="{escape(key)}" type="button">'
                f'<span class="group-kind">{escape(head)}{escape(limit)}</span>'
                f'<span class="group-id">{escape(step.id)}</span></button>{inner}</section>')

    def subpipeline(self, step: PipelineStep, key: str, node: dict[str, Any], pipeline: Pipeline,
                    seen: set[str]) -> str:
        if step.pipeline.expression is not None or not isinstance(step.pipeline.literal, str):
            node["sections"].append(["Note", "This pipeline is written while the run happens, so it can "
                                     "only be drawn from a run's record.", "text"])
            return ""
        path = (pipeline.base_dir / step.pipeline.literal).resolve()
        try:
            child = load_pipeline_file(path)
        except (OSError, PipelineError) as exc:
            node["sections"].append(["Note", f"Could not load {step.pipeline.literal}: {exc}", "text"])
            return ""
        if _identity(child) in seen:
            return ""
        inner = self.pipeline(child, prefix=key + "/", seen=seen | {_identity(child)})
        return (f'<details class="sub"><summary>show the steps of {escape(child.name)}</summary>'
                f"{inner}</details>")


# -------------------------------------------------------------------- helpers
def _asset(name: str) -> str:
    return (Path(__file__).parent / name).read_text(encoding="utf-8")


def _identity(pipeline: Pipeline) -> str:
    return str(pipeline.base_dir.resolve() / pipeline.name)


def _all_ids(steps: list[StepBase]) -> list[str]:
    out = []
    for s in steps:
        out.append(s.id)
        for attr in ("steps", "parallel"):
            out += _all_ids(getattr(s, attr, None) or [])
    return out


def _station(key: str, kind: str, name: str, sub: str, badges: list[str] | None = None) -> str:
    sub = sub if len(sub) <= 64 else sub[:61] + "..."  # the panel shows it in full
    chips = "".join(f'<span class="chip{" checks" if b.endswith(("check", "checks")) else ""}">'
                    f"{escape(b)}</span>" for b in badges or [])
    return (f'<button class="station {kind}" data-node="{escape(key)}" type="button">'
            f'<span class="dot"></span><span class="label"><span class="name">{escape(name)}</span>'
            f'<span class="sub">{escape(sub)}</span>{chips and f"<span class=chips>{chips}</span>"}</span>'
            f"</button>")


def _input_row(name: str, spec: Any) -> list[str]:
    default = f" (default {spec.default!r})" if spec.has_default else ""
    return [name, f"{spec.type}{default}", spec.description or ""]


def _bindings(title: str, bindings: dict[str, Binding]) -> list[Any]:
    rows = [[name, b.expression.source if b.expression is not None
             else json.dumps(b.literal, default=str), ""] for name, b in bindings.items()]
    return [title, rows, "table"] if rows else [title, "none", "text"]


def _binding_exprs(bindings: dict[str, Binding]) -> list[Expression]:
    return [b.expression for b in bindings.values() if b.expression is not None]


def _check(check: Any) -> str:
    if isinstance(check, ExprCheck):
        return f"code: {check.expr.source}" + (f" ({check.message})" if check.message else "")
    if isinstance(check, ReviewCheck):
        return f"reviewer{f' ({check.model})' if check.model else ''}: {check.instruction.strip()}"
    return f"function: {check.function}"


def _reads(exprs: list[Expression], scope: dict[str, Any]) -> list[str]:
    found = set()
    for e in exprs:
        for ref in e.references():
            if ref.root == "inputs":
                found.add(scope["inputs"])
            elif ref.root == "errors" and ref.path and ref.path[0] in scope["steps"]:
                found.add(scope["steps"][ref.path[0]])
            elif ref.root in scope["steps"]:
                found.add(scope["steps"][ref.root])
            elif ref.root in scope["vars"]:
                found.add(scope["vars"][ref.root])
    return sorted(found)


def _link_readers(nodes: dict[str, dict[str, Any]]) -> None:
    for node in nodes.values():
        node.setdefault("readBy", [])
    for key, node in nodes.items():
        for source in node["reads"]:
            if source in nodes:
                nodes[source]["readBy"].append(key)


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{title}}</title>
<style>{{css}}</style>
</head>
<body>
<header class="masthead">
  <h1>{{title}}</h1>
  <p class="legend"><span class="key agent"></span>done by a model
  <span class="key code"></span>plain code. Select a step to see its details.</p>
</header>
<main class="map">{{body}}</main>
<aside id="details" hidden aria-live="polite">
  <button id="close" type="button" aria-label="Close details">×</button>
  <div id="details-body"></div>
</aside>
<script type="application/json" id="nodes">{{data}}</script>
<script>{{js}}</script>
</body>
</html>
"""
