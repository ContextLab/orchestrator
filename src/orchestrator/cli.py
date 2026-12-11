"""Command line: ``orchestrator run``, ``validate``, ``show``, ``plot`` and ``draft``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from .drafting import DRAFT_PIPELINE
from .plot import plot_file
from .providers import local_model
from .report import ReportError
from .runtime import RunFailed, run
from .spec import (
    AgentStep,
    ForEachStep,
    FunctionStep,
    LoopStep,
    ParallelStep,
    PipelineError,
    PipelineStep,
    StepBase,
    ToolStep,
    ValueStep,
    load_pipeline_file,
)
from .validate import validate


def _parse_assignments(items: list[str], what: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"{what} '{item}' must be written name=value")
        key, _, raw = item.partition("=")
        out[key.strip()] = raw
    return out


def _inputs(args: argparse.Namespace) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if args.inputs_file:
        values.update(yaml.safe_load(Path(args.inputs_file).read_text()) or {})
    for key, raw in _parse_assignments(args.input or [], "input").items():
        if raw.startswith("@"):  # -i text=@file.txt reads a file
            values[key] = Path(raw[1:]).read_text()
        else:
            parsed = yaml.safe_load(raw) if raw else ""
            values[key] = raw if isinstance(parsed, dict | type(None)) else parsed
    return values


def _models(items: list[str]) -> dict[str, str]:
    models: dict[str, str] = {}
    for item in items:
        alias, eq, model = item.partition("=")
        if eq and ":" not in alias:
            models[alias] = model
        else:
            models["*"] = item  # one model for every step
    return models


def _describe(step: StepBase, depth: int = 0) -> list[str]:
    pad = "  " * depth
    when = f"  [when {step.when.source}]" if step.when else ""
    if isinstance(step, AgentStep):
        tools = f" tools={','.join(step.tools)}" if step.tools else ""
        checks = f" checks={len(step.check)}" if step.check else ""
        lines = [f"{pad}{step.id}: agent → {step.output}{tools}{checks}{when}"]
    elif isinstance(step, ValueStep):
        lines = [f"{pad}{step.id}: value = {step.value.source}{when}"]
    elif isinstance(step, FunctionStep):
        lines = [f"{pad}{step.id}: function {step.function}{when}"]
    elif isinstance(step, ToolStep):
        lines = [f"{pad}{step.id}: tool {step.tool}{when}"]
    elif isinstance(step, ForEachStep):
        lines = [f"{pad}{step.id}: for each {step.as_} in {step.for_each.source} "
                 f"(max_parallel={step.max_parallel}){when}"]
        for child in step.steps:
            lines += _describe(child, depth + 1)
    elif isinstance(step, LoopStep):
        lines = [f"{pad}{step.id}: repeat until {step.until.source} "
                 f"(max {step.max_iterations}){when}"]
        for child in step.steps:
            lines += _describe(child, depth + 1)
    elif isinstance(step, ParallelStep):
        lines = [f"{pad}{step.id}: in parallel{when}"]
        for child in step.parallel:
            lines += _describe(child, depth + 1)
    elif isinstance(step, PipelineStep):
        target = step.pipeline.literal or step.pipeline.expression.source  # type: ignore[union-attr]
        lines = [f"{pad}{step.id}: pipeline {target}{when}"]
    else:  # pragma: no cover
        lines = [f"{pad}{step.id}: {step.kind}"]
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="orchestrator", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run a pipeline")
    p_run.add_argument("pipeline")
    p_run.add_argument("-i", "--input", action="append",
                       help="input value, name=value (YAML scalar) or name=@file to read a file")
    p_run.add_argument("--inputs-file", help="YAML/JSON file of input values")
    p_run.add_argument("-m", "--model", action="append", default=[],
                       help="alias=provider:model to override one alias, or provider:model for all")
    p_run.add_argument("--runs-dir", default="runs", help="where run records go (default: runs/)")
    p_run.add_argument("--workspace", help="workspace directory (default: <run dir>/workspace)")
    p_run.add_argument("--resume", help="run directory of an earlier run to resume")
    p_run.add_argument("--quiet", action="store_true", help="no progress output")
    p_run.add_argument("--pdf", action="store_true",
                       help="also write report.pdf next to report.md (needs pandoc)")

    p_val = sub.add_parser("validate", help="check pipelines without running them")
    p_val.add_argument("pipelines", nargs="+")

    p_show = sub.add_parser("show", help="print a pipeline's structure and step types")
    p_show.add_argument("pipeline")

    p_plot = sub.add_parser("plot", help="draw a pipeline as a clickable HTML flow chart")
    p_plot.add_argument("pipeline")
    p_plot.add_argument("-o", "--output", help="HTML file to write (default: the pipeline's name + .html)")

    p_draft = sub.add_parser("draft", help="turn an outline (numbered steps or bullets) into a pipeline")
    p_draft.add_argument("outline", help="file with the outline, or - to read it from stdin")
    p_draft.add_argument("-o", "--output",
                         help="where to write the pipeline; helpers.py and test_helpers.py go beside it "
                              "(default: print the pipeline; helpers go in the run's directory)")
    p_draft.add_argument("--name", default="", help="name for the new pipeline")
    p_draft.add_argument("--model", default=None,
                         help="default model for the new pipeline's agent steps")
    p_draft.add_argument("--notes", default="", help="extra guidance: tools, constraints, examples")
    p_draft.add_argument("-m", "--use-model", action="append", default=[], dest="draft_models",
                         help="model for drafting itself: provider:model, or alias=provider:model")
    p_draft.add_argument("--runs-dir", default="runs", help="where run records go (default: runs/)")
    p_draft.add_argument("--no-test", action="store_true",
                         help="do not run the drafted helpers' tests (they make real calls on this machine)")
    p_draft.add_argument("--quiet", action="store_true", help="no progress output")

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            failed = 0
            for path in args.pipelines:
                try:
                    validate(load_pipeline_file(path), start_servers=True)
                    print(f"ok    {path}")
                except PipelineError as exc:
                    failed += 1
                    print(f"FAIL  {exc}")
            return 1 if failed else 0
        if args.command == "show":
            pipeline = load_pipeline_file(args.pipeline)
            validate(pipeline)
            print(f"{pipeline.name}: {pipeline.description or ''}".strip())
            if pipeline.inputs:
                print("inputs:")
                for name, spec in pipeline.inputs.items():
                    print(f"  {name}: {spec.type}")
            print("steps:")
            for step in pipeline.steps:
                for line in _describe(step, 1):
                    print(line)
            if pipeline.outputs:
                print("outputs:")
                for name, expr in pipeline.outputs.items():
                    print(f"  {name} = {expr.source}")
            return 0
        if args.command == "plot":
            out = args.output or Path(args.pipeline).with_suffix(".html").name
            print(f"wrote {plot_file(args.pipeline, out)}", file=sys.stderr)
            return 0
        if args.command == "draft":
            return _draft(args)
        result = run(
            args.pipeline, _inputs(args), models=_models(args.model), runs_dir=args.runs_dir,
            workspace=args.workspace, resume=args.resume, echo=None if args.quiet else sys.stderr,
            pdf=args.pdf,
        )
        print(json.dumps(result.outputs, indent=2, ensure_ascii=False, default=str))
        return 0
    except PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RunFailed as exc:
        print(f"run failed: {exc}", file=sys.stderr)
        return 1
    except ReportError as exc:
        print(f"report: {exc}", file=sys.stderr)
        return 1


def _draft(args: argparse.Namespace) -> int:
    outline = sys.stdin.read() if args.outline == "-" else Path(args.outline).read_text()
    inputs = {"outline": outline, "name": args.name, "notes": args.notes, "test_helpers": not args.no_test}
    model = args.model or local_model()
    if model:
        inputs["model"] = model
        if not args.quiet:
            print(f"the new pipeline's agent steps will use {model}"
                  + ("" if args.model else " (a local LM Studio model; --model to choose another)"),
                  file=sys.stderr)
    result = run(DRAFT_PIPELINE, inputs, models=_models(args.draft_models), runs_dir=args.runs_dir,
                 echo=None if args.quiet else sys.stderr)
    text = result.outputs["yaml"]
    if args.output:
        Path(args.output).write_text(text if text.endswith("\n") else text + "\n")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        print(text)
    folder = Path(args.output).parent if args.output else result.run_dir
    for name, key in (("helpers.py", "helpers"), ("test_helpers.py", "tests")):
        if result.outputs[key].strip():
            (folder / name).write_text(result.outputs[key].rstrip() + "\n")
            print(f"wrote {folder / name}", file=sys.stderr)
    assumptions = result.outputs["assumptions"]
    if assumptions:
        print("\nassumptions (things the outline did not say):", file=sys.stderr)
        for item in assumptions:
            print(f"  - {item}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
