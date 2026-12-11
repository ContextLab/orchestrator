"""The pipeline file format: parsing YAML into typed step objects.

Every step has an ``id`` and exactly one *kind key* that says what it does:

=================  =========================================================================
``instruction``    an **agent step**: an LLM carries out the instruction (optionally using tools)
                   and returns a value of the declared ``output`` type
``value``          a **value step**: evaluates an expression (deterministic, no LLM)
``function``       a **function step**: calls a Python function (``file.py:name`` or ``pkg.mod:name``)
``tool``           a **tool step**: calls one tool directly with ``args`` (no LLM)
``for_each``       a **map**: runs ``steps`` once per list item, optionally in parallel
``until``          a **loop**: repeats ``steps`` until a condition holds (``max_iterations`` required)
``parallel``       a **parallel block**: runs the listed steps at the same time
``pipeline``       a **sub-pipeline**: runs another pipeline (a file, or YAML produced by a step)
=================  =========================================================================

Any step may also have ``when:`` (skip unless the expression is true) and ``description:``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .expr import ExprError, Expression, is_expression_value, value_expression
from .types import Type, TypeSpecError, is_descriptor, parse_type

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
RESERVED_NAMES = {"inputs", "item", "index", "iteration", "previous", "output", "workspace", "errors"}


class PipelineError(ValueError):
    """A pipeline is invalid. ``problems`` lists every problem found, each with its location."""

    def __init__(self, problems: list[str], source: str | None = None):
        self.problems = problems
        self.source = source
        head = f"{source}: " if source else ""
        super().__init__(head + f"{len(problems)} problem(s):\n" + "\n".join(f"  - {p}" for p in problems))


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True, frozen=True)


def _expr(value: Any, where: str) -> Expression:
    if isinstance(value, bool | int | float):
        value = repr(value)
    if not isinstance(value, str):
        raise ValueError(f"{where} must be an expression string")
    try:
        return Expression(value)
    except ExprError as exc:
        raise ValueError(str(exc)) from None


class Binding(_Base):
    """A named input value: either a literal or an expression."""

    literal: Any = None
    expression: Expression | None = None

    @classmethod
    def from_yaml(cls, value: Any) -> Binding:
        if is_expression_value(value):
            return cls(expression=value_expression(value))
        return cls(literal=value)

    def resolve(self, scope: dict[str, Any]) -> Any:
        if self.expression is not None:
            return self.expression.evaluate(scope)
        return self.literal


def _bindings(raw: Any, where: str) -> dict[str, Binding]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping of names to values")
    out = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not IDENT.match(name):
            raise ValueError(f"{where}: name {name!r} must be an identifier")
        try:
            out[name] = Binding.from_yaml(value)
        except ExprError as exc:
            raise ValueError(f"{where}.{name}: {exc}") from None
    return out


# --------------------------------------------------------------------------- checks
class ExprCheck(_Base):
    expr: Expression
    message: str | None = None

    @field_validator("expr", mode="before")
    @classmethod
    def _parse(cls, v: Any) -> Expression:
        return _expr(v, "check expr")


class ReviewCheck(_Base):
    """An independent agent reviews the output. It sees the step's output as ``$output`` (plus any
    ``inputs`` you give it) and must return ``{approved: boolean, feedback: string}``."""

    instruction: str
    inputs: dict[str, Binding] = Field(default_factory=dict)
    model: str | None = None
    tools: list[str] = Field(default_factory=list)
    max_turns: int = 10

    @field_validator("inputs", mode="before")
    @classmethod
    def _inputs(cls, v: Any) -> dict[str, Binding]:
        return _bindings(v, "review.inputs")


class FunctionCheck(_Base):
    """A Python function called as ``fn(output, **inputs)``; it returns a list of problems (empty or
    ``None`` = pass; a string is one problem; ``False`` fails without detail)."""

    function: str
    inputs: dict[str, Binding] = Field(default_factory=dict)

    @field_validator("inputs", mode="before")
    @classmethod
    def _inputs(cls, v: Any) -> dict[str, Binding]:
        return _bindings(v, "check.inputs")


Check = ExprCheck | ReviewCheck | FunctionCheck


def _parse_check(raw: Any) -> Check:
    if not isinstance(raw, dict):
        raise ValueError("each check must be a mapping with 'expr', 'review' or 'function'")
    if "expr" in raw:
        return ExprCheck(**raw)
    if "review" in raw:
        if set(raw) != {"review"}:
            raise ValueError("a review check has only the key 'review'")
        body = raw["review"]
        if isinstance(body, str):
            body = {"instruction": body}
        return ReviewCheck(**body)
    if "function" in raw:
        return FunctionCheck(**raw)
    raise ValueError("each check must have 'expr', 'review' or 'function'")


# ---------------------------------------------------------------------------- steps
class StepBase(_Base):
    id: str
    description: str | None = None
    when: Expression | None = None
    on_error: Literal["fail", "null"] = "fail"

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not IDENT.match(v):
            raise ValueError(f"step id '{v}' must be an identifier (letters, digits, underscores)")
        if v in RESERVED_NAMES:
            raise ValueError(f"step id '{v}' is reserved")
        return v

    @field_validator("on_error", mode="before")
    @classmethod
    def _on_error(cls, v: Any) -> Any:
        # `on_error: null` unquoted is YAML's null; it can only mean the "null" policy
        return "null" if v is None else v

    @field_validator("when", mode="before")
    @classmethod
    def _when(cls, v: Any) -> Expression | None:
        return None if v is None else _expr(v, "when")

    @property
    def kind(self) -> str:
        return KIND_BY_CLASS[type(self)]

    def children(self) -> list[list[StepBase]]:
        return []


class AgentStep(StepBase):
    instruction: str
    inputs: dict[str, Binding] = Field(default_factory=dict)
    output: Type = Field(default_factory=lambda: Type("string"))
    model: str | None = None
    system: str | None = None
    tools: list[str] = Field(default_factory=list)
    max_turns: int = Field(default=30, ge=1)
    retries: int = Field(default=2, ge=0)  # re-asks when the answer does not match the output type
    check: list[Check] = Field(default_factory=list)
    max_attempts: int = Field(default=3, ge=1)  # rounds of checks before the step fails

    @field_validator("inputs", mode="before")
    @classmethod
    def _inputs(cls, v: Any) -> dict[str, Binding]:
        return _bindings(v, "inputs")

    @field_validator("output", mode="before")
    @classmethod
    def _output(cls, v: Any) -> Type:
        try:
            return parse_type(v)
        except TypeSpecError as exc:
            raise ValueError(f"output: {exc}") from None

    @field_validator("check", mode="before")
    @classmethod
    def _check(cls, v: Any) -> list[Check]:
        if v is None:
            return []
        if not isinstance(v, list):
            v = [v]
        return [_parse_check(c) for c in v]


class ValueStep(StepBase):
    value: Expression

    @field_validator("value", mode="before")
    @classmethod
    def _value(cls, v: Any) -> Expression:
        return _expr(v, "value")


class FunctionStep(StepBase):
    function: str
    inputs: dict[str, Binding] = Field(default_factory=dict)
    output: Type | None = None

    @field_validator("inputs", mode="before")
    @classmethod
    def _inputs(cls, v: Any) -> dict[str, Binding]:
        return _bindings(v, "inputs")

    @field_validator("output", mode="before")
    @classmethod
    def _output(cls, v: Any) -> Type | None:
        return None if v is None else parse_type(v)


class ToolStep(StepBase):
    tool: str
    args: dict[str, Binding] = Field(default_factory=dict)

    @field_validator("args", mode="before")
    @classmethod
    def _args(cls, v: Any) -> dict[str, Binding]:
        return _bindings(v, "args")


class ForEachStep(StepBase):
    for_each: Expression
    as_: str = Field(default="item", alias="as")
    max_parallel: int = Field(default=1, ge=1)
    steps: list[StepBase]
    collect: Expression | None = None

    @field_validator("for_each", "collect", mode="before")
    @classmethod
    def _e(cls, v: Any) -> Expression | None:
        return None if v is None else _expr(v, "expression")

    @field_validator("as_")
    @classmethod
    def _as(cls, v: str) -> str:
        if not IDENT.match(v) or v in RESERVED_NAMES - {"item"}:
            raise ValueError(f"'as: {v}' must be an identifier that is not reserved")
        return v

    @field_validator("steps", mode="before")
    @classmethod
    def _steps(cls, v: Any) -> list[StepBase]:
        return parse_steps(v)

    def children(self) -> list[list[StepBase]]:
        return [self.steps]


class LoopStep(StepBase):
    until: Expression
    max_iterations: int = Field(ge=1)
    on_exhausted: Literal["fail", "continue"] = "fail"
    steps: list[StepBase]
    collect: Expression | None = None

    @field_validator("until", "collect", mode="before")
    @classmethod
    def _e(cls, v: Any) -> Expression | None:
        return None if v is None else _expr(v, "expression")

    @field_validator("steps", mode="before")
    @classmethod
    def _steps(cls, v: Any) -> list[StepBase]:
        return parse_steps(v)

    def children(self) -> list[list[StepBase]]:
        return [self.steps]


class ParallelStep(StepBase):
    parallel: list[StepBase]

    @field_validator("parallel", mode="before")
    @classmethod
    def _steps(cls, v: Any) -> list[StepBase]:
        return parse_steps(v)

    def children(self) -> list[list[StepBase]]:
        return [self.parallel]


class PipelineStep(StepBase):
    pipeline: Binding  # a file path (literal) or an expression giving YAML text / a mapping
    inputs: dict[str, Binding] = Field(default_factory=dict)

    @field_validator("pipeline", mode="before")
    @classmethod
    def _pipeline(cls, v: Any) -> Binding:
        return Binding.from_yaml(v)

    @field_validator("inputs", mode="before")
    @classmethod
    def _inputs(cls, v: Any) -> dict[str, Binding]:
        return _bindings(v, "inputs")


KIND_KEYS: list[tuple[str, type[StepBase]]] = [
    ("instruction", AgentStep),
    ("value", ValueStep),
    ("function", FunctionStep),
    ("tool", ToolStep),
    ("for_each", ForEachStep),
    ("until", LoopStep),
    ("parallel", ParallelStep),
    ("pipeline", PipelineStep),
]
KIND_BY_CLASS = {
    AgentStep: "agent",
    ValueStep: "value",
    FunctionStep: "function",
    ToolStep: "tool",
    ForEachStep: "for_each",
    LoopStep: "loop",
    ParallelStep: "parallel",
    PipelineStep: "pipeline",
}


def _format_validation_error(exc: ValidationError, where: str) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err["loc"] if x != "__root__")
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{where}{('.' + loc) if loc else ''}: {msg}")
    return "; ".join(parts)


class StepParseError(ValueError):
    pass


def parse_step(raw: Any) -> StepBase:
    if not isinstance(raw, dict):
        raise StepParseError(f"each step must be a mapping, got {type(raw).__name__}")
    step_id = raw.get("id")
    where = f"step '{step_id}'" if step_id else "a step without an id"
    if not step_id:
        raise StepParseError(f"{where}: every step needs an 'id'")
    kinds = [cls for key, cls in KIND_KEYS if key in raw]
    if not kinds:
        raise StepParseError(
            f"{where}: say what the step does with one of: "
            + ", ".join(k for k, _ in KIND_KEYS)
        )
    if len(kinds) > 1:
        found = [k for k, _ in KIND_KEYS if k in raw]
        raise StepParseError(f"{where}: has more than one kind key ({', '.join(found)})")
    cls = kinds[0]
    try:
        return cls(**raw)
    except ValidationError as exc:
        raise StepParseError(_format_validation_error(exc, where)) from None
    except (ValueError, TypeError) as exc:
        raise StepParseError(f"{where}: {exc}") from None


def parse_steps(raw: Any) -> list[StepBase]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("'steps' must be a non-empty list")
    return [parse_step(item) for item in raw]


# ------------------------------------------------------------------------- pipeline
class InputSpec(_Base):
    type: Type
    default: Any = None
    has_default: bool = False
    description: str | None = None


def _parse_inputs(raw: Any) -> dict[str, InputSpec]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("'inputs' must be a mapping of names to types")
    out = {}
    for name, spec in raw.items():
        if not isinstance(name, str) or not IDENT.match(name):
            raise ValueError(f"input name {name!r} must be an identifier")
        try:
            if is_descriptor(spec):
                t = parse_type(spec["type"])
                description = spec.get("description")
                t = Type(t.kind, t.item, t.fields, t.values, t.optional, description)
                out[name] = InputSpec(
                    type=t,
                    default=spec.get("default"),
                    has_default="default" in spec,
                    description=description,
                )
            else:
                out[name] = InputSpec(type=parse_type(spec))
        except TypeSpecError as exc:
            raise ValueError(f"input '{name}': {exc}") from None
    return out


class McpServer(_Base):
    """An MCP server: a command to start (stdio) or the URL of a running one (streamable HTTP)."""

    command: list[str] | None = None
    url: str | None = None
    env: dict[str, str] = Field(default_factory=dict)  # for commands; values may use $NAME

    @model_validator(mode="after")
    def _one_transport(self) -> McpServer:
        if (self.command is None) == (self.url is None):
            raise ValueError("an MCP server needs exactly one of 'command' (a list) or 'url'")
        if self.command is not None and not self.command:
            raise ValueError("'command' needs at least the program to run")
        if self.url is not None and self.env:
            raise ValueError("'env' applies only to servers started with 'command'")
        return self


class Pipeline(_Base):
    name: str
    description: str | None = None
    inputs: dict[str, InputSpec] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
    tools: dict[str, str] = Field(default_factory=dict)  # custom tool name -> "file.py:function"
    mcp: dict[str, McpServer] = Field(default_factory=dict)  # server name -> how to reach it
    steps: list[StepBase]
    outputs: dict[str, Expression] = Field(default_factory=dict)
    base_dir: Path = Field(default_factory=Path.cwd)  # where relative file references resolve
    source: str | None = None

    @field_validator("inputs", mode="before")
    @classmethod
    def _inputs(cls, v: Any) -> dict[str, InputSpec]:
        return _parse_inputs(v)

    @field_validator("steps", mode="before")
    @classmethod
    def _steps(cls, v: Any) -> list[StepBase]:
        return parse_steps(v)

    @field_validator("outputs", mode="before")
    @classmethod
    def _outputs(cls, v: Any) -> dict[str, Expression]:
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError("'outputs' must map names to expressions")
        return {k: _expr(e, f"outputs.{k}") for k, e in v.items()}

    @field_validator("mcp", mode="before")
    @classmethod
    def _mcp(cls, v: Any) -> Any:
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError("must map server names to servers ({command: [...]} or {url: ...})")
        bad = [k for k in v if not isinstance(k, str) or not IDENT.match(k)]
        if bad:
            raise ValueError(f"server names must be identifiers (letters, digits, _), not {bad[0]!r}")
        return v

    @field_validator("models", "tools", mode="before")
    @classmethod
    def _str_map(cls, v: Any) -> dict[str, str]:
        if v is None:
            return {}
        if not isinstance(v, dict) or not all(isinstance(x, str) for x in v.values()):
            raise ValueError("must be a mapping of names to strings")
        return v

    def all_steps(self) -> list[StepBase]:
        found: list[StepBase] = []

        def walk(steps: list[StepBase]) -> None:
            for step in steps:
                found.append(step)
                for block in step.children():
                    walk(block)

        walk(self.steps)
        return found


TOP_LEVEL_KEYS = {"name", "description", "inputs", "models", "tools", "mcp", "steps", "outputs"}


def parse_pipeline(data: Any, *, base_dir: Path | None = None, source: str | None = None) -> Pipeline:
    """Parse a pipeline from a mapping (already-loaded YAML). Raises :class:`PipelineError`."""
    if not isinstance(data, dict):
        raise PipelineError(["a pipeline must be a YAML mapping"], source)
    unknown = set(data) - TOP_LEVEL_KEYS
    problems = [
        f"unknown top-level key '{k}' (allowed: {', '.join(sorted(TOP_LEVEL_KEYS))})" for k in unknown
    ]
    if "name" not in data:
        problems.append("missing 'name'")
    if "steps" not in data:
        problems.append("missing 'steps'")
    if problems:
        raise PipelineError(problems, source)
    try:
        return Pipeline(
            **{k: v for k, v in data.items() if k in TOP_LEVEL_KEYS},
            base_dir=base_dir or Path.cwd(),
            source=source,
        )
    except ValidationError as exc:
        messages = []
        for err in exc.errors():
            loc = ".".join(str(x) for x in err["loc"])
            msg = err["msg"].removeprefix("Value error, ")
            messages.append(msg if msg.startswith("step ") else f"{loc}: {msg}")
        raise PipelineError(messages, source) from None


def load_yaml_text(text: str, source: str | None = None) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        hint = ""
        if "mapping values are not allowed" in str(exc):
            hint = (" (hint: quote values that contain ': ', e.g. output types like "
                    "\"list[{url: string}]\")")
        elif "while parsing a flow" in str(exc):
            hint = (" (hint: inside {...} or [...], quote types that contain brackets or end in '?', "
                    "e.g. {tags: 'list[string]', note: 'string?'}, or use block style)")
        raise PipelineError([f"invalid YAML: {exc}{hint}"], source) from None


def load_pipeline_file(path: str | Path) -> Pipeline:
    path = Path(path)
    if not path.exists():
        raise PipelineError([f"file not found: {path}"], str(path))
    data = load_yaml_text(path.read_text(), str(path))
    return parse_pipeline(data, base_dir=path.resolve().parent, source=str(path))
