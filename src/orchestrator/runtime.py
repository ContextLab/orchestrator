"""Executing a validated pipeline."""

from __future__ import annotations

import asyncio
import copy
import datetime as dt
import inspect
import json
import secrets
import shutil
import sys
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TextIO

from .agent import AgentEnv, StepFailed, run_agent_step
from .expr import ExprError
from .functions import call_function, load_function
from .mcp_client import open_mcp_tools
from .providers import UsageTotals
from .report import report_pdf, write_report
from .runlog import RunLog, fingerprint, load_completed, redact, run_ending, secrets_in_environment
from .spec import (
    AgentStep,
    ForEachStep,
    FunctionStep,
    LoopStep,
    ParallelStep,
    Pipeline,
    PipelineError,
    PipelineStep,
    StepBase,
    ToolStep,
    ValueStep,
    load_pipeline_file,
    load_yaml_text,
    parse_pipeline,
)
from .tools import ToolContext, ToolError, ToolSpec, call_tool, resolve_tool
from .validate import all_steps, code_execution, step_runs_code, tool_names, validate


class RunFailed(Exception):
    """The run stopped because a step failed. ``run_dir`` holds the full record."""

    def __init__(self, message: str, run_dir: Path | None = None, step: str | None = None):
        super().__init__(message)
        self.run_dir = run_dir
        self.step = step


@dataclass
class RunResult:
    outputs: dict[str, Any]
    run_dir: Path
    workspace: Path
    usage: dict[str, dict[str, int]]
    seconds: float
    warnings: list[str] = field(default_factory=list)
    report: Path | None = None  # report.md (and report.pdf beside it when asked for)


def resolve_inputs(pipeline: Pipeline, given: dict[str, Any]) -> dict[str, Any]:
    problems = [f"unknown input '{k}' (inputs: {', '.join(pipeline.inputs) or 'none'})"
                for k in given if k not in pipeline.inputs]
    values: dict[str, Any] = {}
    for name, spec in pipeline.inputs.items():
        if name in given:
            value = given[name]
        elif spec.has_default:
            value = spec.default
        else:
            problems.append(f"missing input '{name}' ({spec.type})")
            continue
        for problem in spec.type.validate(value):
            problems.append(f"input '{name}': {problem}")
        values[name] = value
    if problems:
        raise PipelineError(problems, pipeline.source)
    return values


class Runner:
    def __init__(self, pipeline: Pipeline, *, log: RunLog, workspace: Path,
                 models: dict[str, str], completed: dict[str, tuple[str, Any]],
                 usage: UsageTotals, warnings: list[str], tool_context: ToolContext,
                 depth: int = 0, untrusted: bool = False, mcp_tools: dict[str, ToolSpec] | None = None):
        self.p = pipeline
        # untrusted: this pipeline (or one that started it) was written during the run, so no step in
        # it may run code on this machine; enforced as each step is reached
        self.untrusted = untrusted
        # $errors: why each on_error: null step last failed (None until it fails, and after a success)
        self.errors: dict[str, str | None] = {s.id: None for s in all_steps(pipeline.steps)
                                              if s.on_error == "null"}
        self.log = log
        self.workspace = workspace
        self.models = models
        self.completed = completed
        self.usage = usage
        self.warnings = warnings
        self.depth = depth
        # mcp_tools: the tools of this pipeline's own servers under mcp:, opened by whoever runs it
        self.tools = {name: resolve_tool(name, pipeline, mcp_tools) for name in tool_names(pipeline)}
        try:
            default_model = self.resolve_model(None)
        except StepFailed:  # the pipeline has no default model
            default_model = ""
        self.tool_context = replace(tool_context, default_model=default_model)
        self.env = AgentEnv(self.resolve_model, self.tools, self.tool_context, log, usage,
                            pipeline.base_dir, reviewer_model=self._alias("reviewer"))

    # ---------------------------------------------------------------- models
    def _alias(self, name: str) -> str | None:
        return self.models.get(name) or self.p.models.get(name)

    def resolve_model(self, model: str | None) -> str:
        """Overrides (``--model alias=...``) win over the pipeline's ``models:``; a bare override
        (``--model provider:name``) replaces every model."""
        if "*" in self.models:
            return self.models["*"]
        name = model or "default"
        resolved = self._alias(name)
        if resolved:
            return resolved
        if model and ":" in model:
            return model
        raise StepFailed(
            f"no model for '{name}': define 'default' under models:, or pass --model"
        )

    # ----------------------------------------------------------------- steps
    async def run_steps(self, steps: list[StepBase], scope: dict[str, Any], prefix: str) -> dict[str, Any]:
        scope = dict(scope)
        for step in steps:
            scope[step.id] = await self.run_step(step, scope, prefix)
            if isinstance(step, ParallelStep):
                children = scope[step.id] or {}  # None when skipped (when:) or failed (on_error: null)
                scope.update({c.id: children.get(c.id) for c in step.parallel})
        return scope

    async def run_step(self, step: StepBase, scope: dict[str, Any], prefix: str) -> Any:
        path = f"{prefix}{step.id}"
        if step.when is not None and not step.when.evaluate(scope):
            self.log.event("step_skipped", path=path)
            self.log.say(f"{'  ' * self._indent(path)}- {path} skipped (when: {step.when.source})")
            return None
        started = time.time()
        try:
            if self.untrusted and (refused := step_runs_code(step)):
                raise StepFailed("a pipeline written during the run may not run code; it uses "
                                 + ", ".join(refused))
            value = await self._dispatch(step, scope, path, started)
            if step.on_error == "null":
                self.errors[step.id] = None
            return value
        except Exception as exc:  # any failure inside a step is that step's failure
            message = f"{type(exc).__name__}: {exc}"
            self.log.event("step_failed", path=path, error=message)
            if step.on_error == "null":
                self.errors[step.id] = message
                warning = f"{path} failed and was set to null (on_error: null): {message}"
                self.warnings.append(warning)
                self.log.say(f"{'  ' * self._indent(path)}! {warning}")
                return None
            if isinstance(exc, RunFailed):
                raise
            raise RunFailed(f"step '{path}' failed: {message}", self.log.run_dir, path) from exc

    def _indent(self, path: str) -> int:
        return path.count("/") + self.depth

    async def _dispatch(self, step: StepBase, scope: dict[str, Any], path: str, started: float) -> Any:
        pad = "  " * self._indent(path)
        if isinstance(step, AgentStep | FunctionStep | ToolStep | ValueStep):
            inputs, label = self._leaf_inputs(step, scope)
            key = fingerprint(_step_signature(step), inputs, label)
            cached = self.completed.get(path)
            if cached and cached[0] == key:
                self.log.event("step_done", path=path, fingerprint=key, output=cached[1], cached=True)
                self.log.say(f"{pad}= {path} (reused from earlier run)")
                return cached[1]
            self.log.event("step_start", path=path, kind=step.kind, model=label, inputs=inputs)
            if isinstance(step, AgentStep):
                self.log.say(f"{pad}> {path} [{label}]")
            output = await self._leaf(step, inputs, label, scope, path)
            seconds = time.time() - started
            self.log.event("step_done", path=path, fingerprint=key, output=output,
                           seconds=round(seconds, 2))
            if isinstance(step, AgentStep):
                self.log.say(f"{pad}✓ {path} ({seconds:.1f}s)")
            return output
        self.log.event("step_start", path=path, kind=step.kind)
        if isinstance(step, ForEachStep):
            output = await self._for_each(step, scope, path)
        elif isinstance(step, LoopStep):
            output = await self._loop(step, scope, path)
        elif isinstance(step, ParallelStep):
            output = await self._parallel(step, scope, path)
        elif isinstance(step, PipelineStep):
            output = await self._pipeline(step, scope, path)
        else:  # pragma: no cover - the parser only produces the kinds above
            raise StepFailed(f"unknown step kind {type(step).__name__}")
        self.log.event("step_done", path=path, output=output, seconds=round(time.time() - started, 2))
        return output

    def _leaf_inputs(self, step: StepBase, scope: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if isinstance(step, AgentStep):
            return {k: b.resolve(scope) for k, b in step.inputs.items()}, self.resolve_model(step.model)
        if isinstance(step, FunctionStep):
            return {k: b.resolve(scope) for k, b in step.inputs.items()}, step.function
        if isinstance(step, ToolStep):
            return {k: b.resolve(scope) for k, b in step.args.items()}, step.tool
        assert isinstance(step, ValueStep)
        refs = {r.root for r in step.value.references()}
        return {name: scope.get(name) for name in sorted(refs)}, "value"

    async def _leaf(self, step: StepBase, inputs: dict[str, Any], label: str,
                    scope: dict[str, Any], path: str) -> Any:
        if isinstance(step, AgentStep):
            return await run_agent_step(self.env, step, inputs, label, scope, path)
        if isinstance(step, ValueStep):
            return step.value.evaluate(scope)
        if isinstance(step, ToolStep):
            spec = self.tools[step.tool]
            result = await call_tool(spec, replace(self.tool_context, step_path=path), copy.deepcopy(inputs))
            self.log.event("tool_call", path=path, tool=step.tool, arguments=inputs,
                           result=json.dumps(result, default=str)[:4000])
            return result
        assert isinstance(step, FunctionStep)
        fn = load_function(step.function, self.p.base_dir)
        kwargs = copy.deepcopy(inputs)  # functions must not change values other steps can see
        if "workspace" in inspect.signature(fn).parameters and "workspace" not in kwargs:
            kwargs["workspace"] = self.workspace
        try:
            output = await call_function(fn, kwargs)
        except (StepFailed, ExprError, ToolError):
            raise
        except Exception as exc:
            raise StepFailed(f"function {step.function} raised {type(exc).__name__}: {exc}") from exc
        if step.output is not None:
            problems = step.output.validate(output)
            if problems:
                raise StepFailed(f"function {step.function} returned a value that does not match "
                                 f"its output type: {'; '.join(problems[:5])}")
        return output

    async def _for_each(self, step: ForEachStep, scope: dict[str, Any], path: str) -> list[Any]:
        items = step.for_each.evaluate(scope)
        if items is None:
            items = []
        if not isinstance(items, list):
            raise StepFailed(f"for_each expects a list, got {type(items).__name__}")
        self.log.say(f"{'  ' * self._indent(path)}* {path}: {len(items)} item(s), "
                     f"up to {step.max_parallel} at a time")
        semaphore = asyncio.Semaphore(step.max_parallel)

        async def one(index: int, item: Any) -> Any:
            async with semaphore:
                inner = {**scope, step.as_: item, "index": index}
                inner = await self.run_steps(step.steps, inner, f"{path}[{index}]/")
                return step.collect.evaluate(inner) if step.collect else inner[step.steps[-1].id]

        return list(await _gather_or_cancel([one(i, x) for i, x in enumerate(items)]))

    async def _loop(self, step: LoopStep, scope: dict[str, Any], path: str) -> Any:
        previous: dict[str, Any] | None = None
        for iteration in range(step.max_iterations):
            inner = {**scope, "iteration": iteration, "previous": previous}
            inner = await self.run_steps(step.steps, inner, f"{path}#{iteration}/")
            previous = {k: inner[k] for k in _body_ids(step)}
            done = step.until.evaluate(inner)
            self.log.event("loop_iteration", path=path, iteration=iteration, done=bool(done))
            if done:
                self.log.say(f"{'  ' * self._indent(path)}* {path}: condition met after "
                             f"{iteration + 1} iteration(s)")
                return step.collect.evaluate(inner) if step.collect else inner[step.steps[-1].id]
        message = (f"loop '{step.id}' reached max_iterations={step.max_iterations} without "
                   f"'{step.until.source}' becoming true")
        if step.on_exhausted == "fail":
            raise StepFailed(message)
        self.warnings.append(message)
        self.log.say(f"{'  ' * self._indent(path)}! {message} (continuing: on_exhausted)")
        return step.collect.evaluate(inner) if step.collect else inner[step.steps[-1].id]

    async def _parallel(self, step: ParallelStep, scope: dict[str, Any], path: str) -> dict[str, Any]:
        results = await _gather_or_cancel(
            [self.run_step(child, scope, f"{path}/") for child in step.parallel]
        )
        return {child.id: result for child, result in zip(step.parallel, results, strict=True)}

    async def _pipeline(self, step: PipelineStep, scope: dict[str, Any], path: str) -> dict[str, Any]:
        ref = step.pipeline.resolve(scope)
        if step.pipeline.expression is None:
            child = load_pipeline_file((self.p.base_dir / ref).resolve())
        else:
            data = load_yaml_text(ref, f"{path}.pipeline") if isinstance(ref, str) else ref
            child = parse_pipeline(data, base_dir=self.p.base_dir, source=f"{path} (generated)")
        untrusted = self.untrusted or step.pipeline.expression is not None
        if untrusted:
            refused = code_execution(child)
            if refused:
                raise StepFailed("a pipeline written during the run may not run code; it uses "
                                 + ", ".join(refused))
        # a thread: starting the child's servers must not stall the other steps running now
        await asyncio.to_thread(validate, child, start_servers=True)
        child = child.model_copy(update={"models": {**self.p.models, **child.models}})
        inputs = resolve_inputs(child, {k: b.resolve(scope) for k, b in step.inputs.items()})
        self.log.say(f"{'  ' * self._indent(path)}* {path}: running pipeline '{child.name}'")
        async with open_mcp_tools(child.mcp, child.base_dir) as mcp_tools:
            runner = Runner(child, log=self.log, workspace=self.workspace,
                            models=self.models, completed=self.completed,
                            usage=self.usage, warnings=self.warnings, depth=self._indent(path) + 1,
                            untrusted=untrusted,
                            tool_context=replace(self.tool_context, pipeline_name=child.name),
                            mcp_tools=mcp_tools)
            root = _root_scope(inputs, self.workspace, runner.errors)
            inner = await runner.run_steps(child.steps, root, f"{path}/")
            return {k: e.evaluate(inner) for k, e in child.outputs.items()}


def _step_signature(step: StepBase) -> str:
    """A stable text form of a step's definition (for resume fingerprints)."""
    return repr(step)


def _body_ids(step: LoopStep) -> set[str]:
    ids = set()
    for s in step.steps:
        ids.add(s.id)
        if isinstance(s, ParallelStep):
            ids.update(c.id for c in s.parallel)
    return ids


async def _gather_or_cancel(coros: list[Any]) -> list[Any]:
    """Run concurrently; if one fails, cancel the rest and re-raise the first failure."""
    tasks = [asyncio.ensure_future(c) for c in coros]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _root_scope(inputs: dict[str, Any], workspace: Path, errors: dict[str, str | None]) -> dict[str, Any]:
    return {"inputs": inputs, "workspace": str(workspace), "errors": errors}


def new_run_dir(runs_dir: Path, name: str) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in name)[:40]
    return runs_dir / f"{stamp}-{safe}-{secrets.token_hex(2)}"


async def arun(pipeline: Pipeline, inputs: dict[str, Any] | None = None, *,
               models: dict[str, str] | None = None, runs_dir: str | Path = "runs",
               workspace: str | Path | None = None, resume: str | Path | None = None,
               echo: TextIO | None = sys.stderr, pdf: bool = False) -> RunResult:
    """Validate and run a pipeline. Raises :class:`PipelineError` (invalid pipeline or inputs) or
    :class:`RunFailed` (a step failed; the run record says why). Every run writes a readable
    ``report.md`` in its run directory; ``pdf=True`` also converts it to ``report.pdf`` (needs pandoc)."""
    validate(pipeline, start_servers=True)
    values = resolve_inputs(pipeline, inputs or {})
    completed: dict[str, tuple[str, Any]] = {}
    ending = ""
    if resume is not None:
        run_dir = Path(resume)
        completed = load_completed(run_dir)
        ending = _ENDINGS[run_ending(run_dir)]
    else:
        run_dir = new_run_dir(Path(runs_dir), pipeline.name)
    ws = Path(workspace) if workspace is not None else run_dir / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    usage = UsageTotals()
    warnings: list[str] = []
    started = time.time()
    with RunLog(run_dir, echo=echo) as log:
        log.event("run_start", pipeline=pipeline.name, source=pipeline.source, inputs=values,
                  models=models or {}, workspace=str(ws), resumed=resume is not None)
        if pipeline.source and resume is None:
            shutil.copyfile(pipeline.source, run_dir / "pipeline.yaml")
        log.say(f"Running '{pipeline.name}' → {run_dir}"
                + (f" (resumed; the run it resumes {ending})" if ending else ""))
        tool_context = ToolContext(ws, run_id=run_dir.name, pipeline_name=pipeline.name, usage=usage,
                                   log=log)
        try:
            # background processes and MCP servers are closed however the run ends
            async with AsyncExitStack() as cleanup:
                cleanup.push_async_callback(tool_context.close)
                try:
                    mcp_tools = await cleanup.enter_async_context(open_mcp_tools(pipeline.mcp,
                                                                                 pipeline.base_dir))
                except ToolError as exc:  # a server did not start
                    raise RunFailed(str(exc), run_dir) from exc
                runner = Runner(pipeline, log=log, workspace=ws, models=models or {}, completed=completed,
                                usage=usage, warnings=warnings, tool_context=tool_context,
                                mcp_tools=mcp_tools)
                scope = await runner.run_steps(pipeline.steps, _root_scope(values, ws, runner.errors), "")
                outputs = {k: e.evaluate(scope) for k, e in pipeline.outputs.items()}
        except RunFailed as exc:
            log.event("run_failed", error=str(exc), usage=usage.as_dict())
            log.say(f"✗ {exc}\n  record: {run_dir / 'events.jsonl'}")
            raise
        except ExprError as exc:
            log.event("run_failed", error=str(exc), usage=usage.as_dict())
            raise RunFailed(f"outputs: {exc}", run_dir) from exc
        except asyncio.CancelledError:  # Ctrl-C (asyncio.run then cancels the run) or a caller's cancel
            seconds = time.time() - started
            log.event("run_interrupted", usage=usage.as_dict(), seconds=round(seconds, 2))
            write_report(pipeline.name, pipeline.description, _shown(values), {}, run_dir, ws,
                         seconds=seconds, tokens=_tokens(usage.as_dict()), warnings=_shown(warnings),
                         interrupted=True)
            log.say(f"✗ interrupted after {seconds:.1f}s\n  record: {run_dir / 'events.jsonl'}")
            raise
        seconds = time.time() - started
        result = RunResult(outputs, run_dir, ws, usage.as_dict(), round(seconds, 2), warnings)
        log.event("run_done", outputs=outputs, usage=result.usage, seconds=result.seconds,
                  warnings=warnings)
        shown_outputs = _shown(outputs)
        (run_dir / "outputs.json").write_text(json.dumps(shown_outputs, indent=2, ensure_ascii=False))
        tokens = _tokens(result.usage)
        result.report = write_report(pipeline.name, pipeline.description, _shown(values), shown_outputs,
                                     run_dir, ws, seconds=seconds, tokens=tokens, warnings=_shown(warnings))
        if pdf:
            await report_pdf(result.report, ws, timeout=tool_context.shell_timeout)
        log.say(f"✓ done in {seconds:.1f}s, {tokens:,} tokens"
                + (f", {len(warnings)} warning(s)" if warnings else "")
                + f"\n  report: {result.report.with_suffix('.pdf') if pdf else result.report}")
    return result


def _shown(value: Any) -> Any:
    """``value`` as the files in the run directory show it: secrets hidden as the record hides them
    (RunResult.outputs keeps them)."""
    return redact(json.loads(json.dumps(value, default=str)), secrets_in_environment())


def _tokens(usage: dict[str, dict[str, int]]) -> int:
    return sum(u["input_tokens"] + u["output_tokens"] for u in usage.values())


_ENDINGS = {"done": "finished", "failed": "failed", "interrupted": "was interrupted",
            None: "has no record of how it ended (it was killed, or is still running)"}


def run(pipeline: Pipeline | str | Path, inputs: dict[str, Any] | None = None, **kwargs: Any) -> RunResult:
    """Synchronous wrapper around :func:`arun`; accepts a :class:`Pipeline` or a file path."""
    if not isinstance(pipeline, Pipeline):
        pipeline = load_pipeline_file(pipeline)
    return asyncio.run(arun(pipeline, inputs, **kwargs))
