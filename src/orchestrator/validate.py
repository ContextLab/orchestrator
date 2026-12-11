"""Static checks run before anything executes.

The runtime relies on these checks; it never re-interprets the pipeline differently. Checks:

- step ids are unique across the whole pipeline
- every ``$reference`` names something in scope at that point, and its field path exists in the
  referenced value's type (when the type is known)
- every ``{{placeholder}}`` in an instruction names one of the step's inputs (and a valid field path)
- models are aliases defined in ``models:`` or ``provider:model`` strings with a known provider
- tools exist (built-in, declared under ``tools:``, saved, or listed by a server under ``mcp:``, which
  is started to list them) and tool steps pass the tool's required arguments and no others
- agent output types are concrete (no ``any``)
- function references can be imported
- sub-pipeline files exist and are themselves valid
"""

from __future__ import annotations

from pathlib import Path

from . import placeholders
from .expr import Expression, Reference
from .functions import FunctionLoadError, load_function
from .mcp_client import list_mcp_tools
from .providers import known_provider, split_model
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
from .tools import BUILTIN_TOOLS, CODE_TOOLS, ToolError, ToolSpec, resolve_tool
from .types import ANY, BOOLEAN, INTEGER, STRING, Type, list_of, obj

REVIEW_OUTPUT = obj(approved=BOOLEAN, feedback=STRING)

Scope = dict[str, Type]


class Validator:
    def __init__(self, pipeline: Pipeline, visiting: frozenset[Path] = frozenset(), *,
                 start_servers: bool = False):
        self.p = pipeline
        # start the servers under mcp: to list their tools; when false, <server>.<tool> is checked
        # by server name only (model-written YAML is validated this way: nothing is started)
        self.start_servers = start_servers
        source = Path(pipeline.source) if pipeline.source else None
        self.visiting = visiting | ({source.resolve()} if source and source.is_file() else set())
        self.problems: list[str] = []
        self.step_types: dict[str, Type] = {}
        self.tool_specs: dict[str, ToolSpec | str] = {}  # resolved on first use; or the error text
        self.mcp_tools: dict[str, ToolSpec] = {}  # every listed tool of the servers under mcp:
        self.mcp_failed: set[str] = set()  # servers that did not start (reported once, at mcp.<name>)

    def error(self, where: str, message: str) -> None:
        self.problems.append(f"{where}: {message}")

    # ------------------------------------------------------------------ entry
    def run(self) -> dict[str, Type]:
        self._check_ids()
        self._check_models()
        self._list_mcp_tools()
        self._load_custom_tools()
        scope: Scope = {"inputs": obj(**{k: v.type for k, v in self.p.inputs.items()})
                        if self.p.inputs else Type("object", fields=()),
                        "workspace": STRING,
                        "errors": obj(**{s.id: STRING.as_optional() for s in all_steps(self.p.steps)
                                         if s.on_error == "null"})}
        scope = self._steps(self.p.steps, scope)
        for name, expr in self.p.outputs.items():
            self._expr(expr, scope, f"outputs.{name}")
        for name, spec in self.p.inputs.items():
            if spec.has_default and spec.default is not None:
                for problem in spec.type.validate(spec.default):
                    self.error(f"inputs.{name}.default", problem)
        return self.step_types

    def _check_ids(self) -> None:
        seen: set[str] = set()
        for step in self.p.all_steps():
            if step.id in seen:
                self.error(f"step '{step.id}'", "duplicate step id (ids must be unique in a pipeline)")
            seen.add(step.id)

    def _check_models(self) -> None:
        for alias, model in self.p.models.items():
            if ":" not in model:
                self.error(f"models.{alias}", f"'{model}' must be written provider:model")
            elif not known_provider(split_model(model)[0]):
                self.error(f"models.{alias}", f"unknown provider in '{model}'")

    def _model(self, model: str | None, where: str) -> None:
        if model is None:
            return  # falls back to the 'default' alias or the run's --model
        if model in self.p.models:
            return
        if ":" in model and known_provider(split_model(model)[0]):
            return
        self.error(where, f"model '{model}' is neither an alias in 'models:' nor provider:model")

    def _list_mcp_tools(self) -> None:
        """Start each server once (up to START_TIMEOUT) to learn its tools; a failure is a problem.
        Every tool's model-facing name must be its own: not another server tool's, and not the name
        of a built-in, mapped or saved tool."""
        if not self.start_servers:
            return
        for name, server in self.p.mcp.items():
            try:
                listed = list_mcp_tools(name, server, self.p.base_dir)
            except ToolError as exc:
                self.mcp_failed.add(name)
                self.error(f"mcp.{name}", str(exc))
                continue
            for full, spec in listed.items():
                clash = next((other for other, s in self.mcp_tools.items() if s.name == spec.name), None)
                if clash is None:
                    try:
                        resolve_tool(spec.name, self.p)
                        clash = f"the tool '{spec.name}'"
                    except (FunctionLoadError, TypeError, ValueError):
                        pass
                else:
                    clash = f"'{clash}'"
                if clash:
                    self.error(f"mcp.{name}", f"'{full}' and {clash} have the same name for models "
                               f"('{spec.name}'); rename one")
                self.mcp_tools[full] = spec

    def _load_custom_tools(self) -> None:
        for name in self.p.tools:
            self._tool(name, f"tools.{name}")

    def _tool(self, name: str, where: str) -> ToolSpec | None:
        server, dot, _ = name.partition(".")
        if dot and server in self.p.mcp and (server in self.mcp_failed or not self.start_servers):
            return None  # failure reported at mcp.<server>; or not started, so the name is all we know
        if name not in self.tool_specs:
            try:
                self.tool_specs[name] = resolve_tool(name, self.p, self.mcp_tools)
            except (FunctionLoadError, TypeError, ValueError) as exc:
                self.tool_specs[name] = str(exc)
        spec = self.tool_specs[name]
        if isinstance(spec, str):
            self.error(where, spec)
            return None
        return spec

    # ------------------------------------------------------------ expressions
    def _ref_type(self, ref: Reference, scope: Scope, where: str) -> Type | None:
        if ref.root not in scope:
            available = ", ".join("$" + k for k in sorted(scope))
            self.error(where, f"'${ref.root}' is not available here (available: {available})")
            return None
        try:
            return scope[ref.root].lookup(list(ref.path))
        except KeyError as exc:
            self.error(where, f"{ref}: {exc.args[0]}")
            return None

    def _expr(self, expr: Expression, scope: Scope, where: str) -> Type:
        for ref in expr.references():
            self._ref_type(ref, scope, where)
        self._argument_kinds(expr, scope, where)
        bare = expr.bare_reference()
        if bare is not None and bare.root in scope:
            try:
                return scope[bare.root].lookup(list(bare.path))
            except KeyError:
                return ANY
        return ANY

    def _argument_kinds(self, expr: Expression, scope: Scope, where: str) -> None:
        """A function given a value whose type is known to be the wrong kind (e.g. text functions given
        a tool's result object), caught before the run instead of failing or misbehaving during it."""
        for fn, position, ref in dict.fromkeys(expr.call_arguments()):  # each mistake once
            allowed = _ARGUMENT_KINDS.get(fn)
            if position != 0 or allowed is None or ref.root not in scope:
                continue
            try:
                t = scope[ref.root].lookup(list(ref.path))
            except KeyError:
                continue  # reported by _ref_type
            kind = "string" if t.kind == "enum" else t.kind
            if kind == "any" or kind in allowed:
                continue
            hint = ""
            if t.kind == "object" and "string" in allowed:
                text_fields = [k for k, v in t.fields if v.kind == "string"]
                if len(text_fields) == 1:
                    hint = f"; did you mean {ref}.{text_fields[0]}?"
                elif text_fields:
                    hint = f"; its text fields are {', '.join(f'{ref}.{k}' for k in text_fields)}"
            needs = " or ".join(_KIND_NAMES[k] for k in sorted(allowed, key=lambda k: k != "string"))
            self.error(where, f"{fn}() needs {needs}, but {ref} is {t} in '{expr.source}'{hint}")

    def _binding(self, b: Binding, scope: Scope, where: str) -> Type:
        if b.expression is not None:
            return self._expr(b.expression, scope, where)
        return ANY

    def _bindings(self, bindings: dict[str, Binding], scope: Scope, where: str) -> dict[str, Type]:
        return {k: self._binding(v, scope, f"{where}.{k}") for k, v in bindings.items()}

    # ------------------------------------------------------------------ steps
    def _steps(self, steps: list[StepBase], scope: Scope) -> Scope:
        scope = dict(scope)
        for step in steps:
            t = self._step(step, scope)
            if step.when is not None or step.on_error == "null":
                t = t.as_optional()
            self.step_types[step.id] = t
            scope[step.id] = t
            if isinstance(step, ParallelStep):
                for child in step.parallel:
                    child_type = self.step_types.get(child.id, ANY)
                    if step.when is not None or step.on_error == "null":
                        child_type = child_type.as_optional()
                    self.step_types[child.id] = scope[child.id] = child_type
        return scope

    def _step(self, step: StepBase, scope: Scope) -> Type:
        where = f"step '{step.id}'"
        if step.when is not None:
            self._expr(step.when, scope, f"{where}.when")
        method = getattr(self, "_" + type(step).__name__)
        return method(step, scope, where)

    def _AgentStep(self, step: AgentStep, scope: Scope, where: str) -> Type:  # noqa: N802
        input_types = self._bindings(step.inputs, scope, f"{where}.inputs")
        self._placeholders(step.instruction, input_types, where)
        if step.output.contains_any():
            self.error(f"{where}.output", "agent outputs need concrete types ('any' is not allowed)")
        self._model(step.model, f"{where}.model")
        self._tools(step.tools, f"{where}.tools")
        check_scope = {**scope, "output": step.output}
        for i, check in enumerate(step.check):
            cwhere = f"{where}.check[{i}]"
            if isinstance(check, ExprCheck):
                self._expr(check.expr, check_scope, cwhere)
            elif isinstance(check, ReviewCheck):
                self._bindings(check.inputs, check_scope, f"{cwhere}.inputs")
                self._model(check.model, f"{cwhere}.model")
                self._tools(check.tools, f"{cwhere}.tools")
                review_types = {"output": step.output, **{k: ANY for k in check.inputs}}
                self._placeholders(check.instruction, review_types, cwhere)
            elif isinstance(check, FunctionCheck):
                self._bindings(check.inputs, check_scope, f"{cwhere}.inputs")
                self._function(check.function, cwhere)
        return step.output

    def _placeholders(self, text: str, input_types: dict[str, Type], where: str) -> None:
        for content in placeholders.find(text):
            try:
                root, path = placeholders.parse(content)
            except ValueError as exc:
                self.error(where, str(exc))
                continue
            if root not in input_types:
                self.error(where, f"'{{{{{content.strip()}}}}}' uses '{root}', which is not one of the "
                           f"inputs ({', '.join(input_types) or 'none'})")
                continue
            try:
                input_types[root].lookup(path)
            except KeyError as exc:
                self.error(where, f"'{{{{{content.strip()}}}}}': {exc.args[0]}")

    def _ValueStep(self, step: ValueStep, scope: Scope, where: str) -> Type:  # noqa: N802
        return self._expr(step.value, scope, f"{where}.value")

    def _FunctionStep(self, step: FunctionStep, scope: Scope, where: str) -> Type:  # noqa: N802
        self._bindings(step.inputs, scope, f"{where}.inputs")
        self._function(step.function, where)
        return step.output or ANY

    def _function(self, ref: str, where: str) -> None:
        try:
            load_function(ref, self.p.base_dir)
        except FunctionLoadError as exc:
            self.error(where, str(exc))

    def _ToolStep(self, step: ToolStep, scope: Scope, where: str) -> Type:  # noqa: N802
        self._bindings(step.args, scope, f"{where}.args")
        spec = self._tool(step.tool, where)
        if spec is None:
            return ANY
        expected = set(spec.parameters["properties"])
        given = set(step.args)
        if missing := set(spec.parameters.get("required", expected)) - given - spec.optional:
            self.error(where, f"tool '{step.tool}' needs args: {', '.join(sorted(missing))}")
        if extra := given - expected:
            self.error(where, f"tool '{step.tool}' has no args: {', '.join(sorted(extra))}")
        return spec.result_type

    def _tools(self, names: list[str], where: str) -> None:
        for name in names:
            self._tool(name, where)

    def _ForEachStep(self, step: ForEachStep, scope: Scope, where: str) -> Type:  # noqa: N802
        list_type = self._expr(step.for_each, scope, f"{where}.for_each")
        if list_type.kind not in ("list", "any"):
            self.error(f"{where}.for_each", f"expects a list but the expression has type {list_type}")
        item = list_type.item if list_type.kind == "list" else ANY
        inner = {**scope, step.as_: item, "index": INTEGER}  # type: ignore[dict-item]
        inner = self._steps(step.steps, inner)
        if step.collect is not None:
            result = self._expr(step.collect, inner, f"{where}.collect")
        else:
            result = inner[step.steps[-1].id]
        return list_of(result)

    def _LoopStep(self, step: LoopStep, scope: Scope, where: str) -> Type:  # noqa: N802
        # $previous holds the previous iteration's step results (null on the first iteration).
        # Its type is only known after the body is checked, so check the body twice.
        previous = Type("object", fields=(), optional=True)
        for pass_number in range(2):
            mark = len(self.problems)
            inner = {**scope, "iteration": INTEGER, "previous": previous}
            body = self._steps(step.steps, inner)
            previous = Type(
                "object", fields=tuple((s.id, body[s.id]) for s in _flat(step.steps)), optional=True
            )
            if pass_number == 0:
                del self.problems[mark:]
        self._expr(step.until, body, f"{where}.until")
        if step.collect is not None:
            return self._expr(step.collect, body, f"{where}.collect")
        return body[step.steps[-1].id]

    def _ParallelStep(self, step: ParallelStep, scope: Scope, where: str) -> Type:  # noqa: N802
        fields = []
        for child in step.parallel:
            # siblings run at the same time, so they cannot see each other
            t = self._step(child, scope)
            if child.when is not None or child.on_error == "null":
                t = t.as_optional()
            self.step_types[child.id] = t
            fields.append((child.id, t))
        return Type("object", fields=tuple(fields))

    def _PipelineStep(self, step: PipelineStep, scope: Scope, where: str) -> Type:  # noqa: N802
        self._bindings(step.inputs, scope, f"{where}.inputs")
        if step.pipeline.expression is not None:
            self._binding(step.pipeline, scope, f"{where}.pipeline")
            return ANY  # produced at run time; validated just before it runs
        ref = step.pipeline.literal
        if not isinstance(ref, str):
            self.error(where, "'pipeline' must be a file path or an expression")
            return ANY
        path = (self.p.base_dir / ref).resolve()
        if path in self.visiting:
            self.error(where, f"'{ref}' runs itself (sub-pipelines cannot be recursive)")
            return ANY
        try:
            child = load_pipeline_file(path)
            child_types = Validator(child, self.visiting | {path}, start_servers=self.start_servers)
            child_types.run()
            for problem in child_types.problems:
                self.error(where, f"in {ref}: {problem}")
        except PipelineError as exc:
            for problem in exc.problems:
                self.error(where, f"in {ref}: {problem}")
            return ANY
        for name, binding in step.inputs.items():
            if name not in child.inputs:
                self.error(f"{where}.inputs", f"'{ref}' has no input '{name}'")
            elif binding.expression is None:
                for problem in child.inputs[name].type.validate(binding.literal):
                    self.error(f"{where}.inputs.{name}", f"{problem} (write expressions as '$...' "
                               "or '=...')")
        for name, spec in child.inputs.items():
            if name not in step.inputs and not spec.has_default:
                self.error(f"{where}.inputs", f"'{ref}' needs input '{name}'")
        return Type("object", fields=tuple((k, ANY) for k in child.outputs))


_KIND_NAMES = {"string": "text", "list": "a list", "object": "an object"}

# the kinds of value each function's first argument may be (any other kind is a validation error);
# `x in $obj` tests an object's keys, so contains() does not take objects
_ARGUMENT_KINDS: dict[str, set[str]] = {
    **{fn: {"string"} for fn in ("lower", "upper", "strip", "startswith", "endswith", "split")},
    **{fn: {"string", "list"} for fn in ("contains", "count", "len")},
    **{fn: {"list"} for fn in ("unique", "flatten", "join", "sum", "any", "all")},
    **{fn: {"object"} for fn in ("keys", "values", "get")},
}


def _flat(steps: list[StepBase]) -> list[StepBase]:
    out = []
    for s in steps:
        out.append(s)
        if isinstance(s, ParallelStep):
            out.extend(s.parallel)
    return out


def validate(pipeline: Pipeline, *, start_servers: bool = False) -> dict[str, Type]:
    """Validate a pipeline; return the inferred type of every step. Raises :class:`PipelineError`.
    ``start_servers`` starts the servers under ``mcp:`` to check their tools' names and arguments
    (for pipelines about to run, or that you asked to validate); otherwise only the server names
    are checked, and nothing is started."""
    v = Validator(pipeline, start_servers=start_servers)
    types = v.run()
    if v.problems:
        raise PipelineError(v.problems, pipeline.source)
    return types


def all_steps(steps: list[StepBase]) -> list[StepBase]:
    """Every step, including those nested in for_each, until and parallel bodies."""
    out = []
    for step in steps:
        out.append(step)
        if isinstance(step, ForEachStep | LoopStep):
            out.extend(all_steps(step.steps))
        if isinstance(step, ParallelStep):
            out.extend(all_steps(step.parallel))
    return out


def step_tools(step: StepBase) -> list[tuple[str, str]]:
    """The tools this one step (not its children) uses, as (description, tool name); descriptions
    say where the tool is used: the step itself, or the reviewer of one of its checks."""
    where = f"step '{step.id}'"
    found = []
    if isinstance(step, ToolStep):
        found.append((where, step.tool))
    if isinstance(step, AgentStep):
        found.extend((where, t) for t in step.tools)
        for check in step.check:
            if isinstance(check, ReviewCheck):
                found.extend((f"the reviewer of {where}", t) for t in check.tools)
    return found


def tool_names(pipeline: Pipeline) -> set[str]:
    """Every tool this pipeline's own steps (not sub-pipelines) can use, including the map."""
    return set(pipeline.tools) | {t for step in all_steps(pipeline.steps) for _, t in step_tools(step)}


def is_code_tool(name: str) -> bool:
    """Built-in tools say whether they run code; every other (custom, saved or MCP) tool does."""
    return name in CODE_TOOLS or name not in BUILTIN_TOOLS


def step_runs_code(step: StepBase) -> list[str]:
    """How this one step (not its children) would run code on this machine, if at all."""
    where = f"step '{step.id}'"
    found = []
    if isinstance(step, FunctionStep):
        found.append(f"{where} (function {step.function})")
    found.extend(f"{used} (tool {t})" for used, t in step_tools(step) if is_code_tool(t))
    if isinstance(step, AgentStep):
        found.extend(f"a check on {where} (function {c.function})"
                     for c in step.check if isinstance(c, FunctionCheck))
    return found


def code_execution(pipeline: Pipeline, seen: frozenset[Path] = frozenset()) -> list[str]:
    """Every way a pipeline could run code on this machine: custom tools, MCP servers (a command runs
    here; a URL server is reached from here), function steps and checks,
    the shell/run_python tools (as tool steps or given to agents and reviewers), and sub-pipeline files
    that do any of these or cannot be read yet. Pipelines written by a model must have none. (This is
    the early, whole-pipeline check; the runtime also refuses each such step as it is reached.)"""
    found = [f"custom tool '{name}' ({ref})" for name, ref in pipeline.tools.items()]
    found += [f"MCP server '{name}' ("
              + (f"command {' '.join(server.command)}" if server.command is not None else f"url {server.url}")
              + ")" for name, server in pipeline.mcp.items()]

    def walk(steps: list[StepBase]) -> None:
        for step in steps:
            found.extend(step_runs_code(step))
            if isinstance(step, PipelineStep) and step.pipeline.expression is None:
                path = (pipeline.base_dir / str(step.pipeline.literal)).resolve()
                if path in seen:
                    continue
                try:
                    child = load_pipeline_file(path)
                except PipelineError:
                    found.append(f"step '{step.id}' (pipeline file {step.pipeline.literal} cannot be read)")
                    continue
                found.extend(f"step '{step.id}' → {item}" for item in code_execution(child, seen | {path}))
            if isinstance(step, ForEachStep | LoopStep):
                walk(step.steps)
            if isinstance(step, ParallelStep):
                walk(step.parallel)

    walk(pipeline.steps)
    return found


def problems(pipeline_yaml: str, base_dir: Path | None = None) -> list[str]:
    """Validation problems for pipeline YAML text (empty list when valid). Useful as a check function
    for steps that write pipelines. Relative file references resolve in ``base_dir`` (default: the
    current directory). MCP servers are never started here: their tools are checked by server name."""
    from .spec import load_yaml_text, parse_pipeline

    try:
        validate(parse_pipeline(load_yaml_text(pipeline_yaml), base_dir=base_dir))
    except PipelineError as exc:
        return exc.problems
    return []
