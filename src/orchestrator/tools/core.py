"""Shared tool machinery: the tool types, schema helpers, process runner and custom-tool wrapper."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import inspect
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import time
import types as pytypes
import typing
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..types import Type, from_annotation

MAX_OUTPUT_CHARS = 20_000
SHELL_TIMEOUT = 300.0  # seconds a program or model call may take (ToolContext.shell_timeout); fixed


@dataclass
class ToolContext:
    workspace: Path
    shell_timeout: float = SHELL_TIMEOUT
    fetch_timeout: float = 30.0
    run_id: str = ""
    step_path: str = ""
    pipeline_name: str = ""
    data_dir: Path = field(default_factory=lambda: Path(
        os.environ.get("ORCHESTRATOR_DATA_DIR", "~/.local/share/orchestrator")).expanduser())
    model: str = ""  # the agent step's model ("" outside agent steps)
    default_model: str = ""  # the pipeline's default model (models: default, or --model); "" if none
    model_accepts_images: bool = False  # whether that model takes images (providers.accepts_images)
    # images a tool shows the model; the agent loop gives each tool call its own list and sends
    # what is in it after the call's result
    attach_images: list[Path] = field(default_factory=list)
    # shared by every step of the run (dataclasses.replace passes the same object on)
    processes: dict[str, Any] = field(default_factory=dict)
    # the run's one browser (playwright, browser, page; empty until the browser tool is first used)
    browser: dict[str, Any] = field(default_factory=dict)
    browser_lock: asyncio.Lock = field(default_factory=asyncio.Lock)  # one browser action at a time
    # the run's token totals (providers.UsageTotals) and record (runlog.RunLog), shared by every step,
    # so tools that call a model count its tokens; None outside a run
    usage: Any = None
    log: Any = None

    async def close(self) -> None:
        """Close the browser; kill every background process left running and wait (up to 5 s each)
        for it to exit."""
        if self.browser:
            try:
                await asyncio.wait_for(self._close_browser(), 10)
            except Exception:  # a browser that cannot close (or takes over 10 s) must not stop the rest
                pass
            self.browser.clear()
        for proc in self.processes.values():
            try:  # also when the leader has exited: its children may still hold the group
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            if proc.returncode is None:
                try:
                    await asyncio.wait_for(_kill_group(proc), 5)
                except TimeoutError:
                    pass
            else:
                try:
                    await asyncio.wait_for(proc.wait(), 5)  # lets a background reader finish
                except TimeoutError:
                    pass
        self.processes.clear()

    async def _close_browser(self) -> None:
        try:
            await self.browser["browser"].close()
        finally:
            await self.browser["playwright"].stop()

    def path(self, relative: str) -> Path:
        """Resolve a path inside the workspace; refuse paths that escape it."""
        candidate = (self.workspace / relative).resolve()
        root = self.workspace.resolve()
        if candidate != root and root not in candidate.parents:
            raise ToolError(f"path '{relative}' is outside the workspace")
        return candidate


class ToolError(Exception):
    """A tool could not do what was asked; the message is returned to the agent."""


@dataclass(frozen=True)
class ToolSpec:
    name: str  # the name models call it by
    description: str
    parameters: dict[str, Any]  # JSON schema (object); strict unless ``strict`` is false
    result_type: Type
    fn: Callable[..., Awaitable[Any]]  # async fn(ctx, **args)
    strict: bool = True  # whether ``parameters`` is in the strict subset (MCP servers' schemas are not)
    # parameters a tool step may leave out (they have defaults); models pass null for them instead,
    # since strict schemas list every parameter as required
    optional: frozenset[str] = frozenset()
    defaults: dict[str, Any] = field(default_factory=dict)  # of each optional parameter, for the docs

    def definition(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


_OS_FIXES = {
    errno.EACCES: "check its permissions and those of the folders above it, or use another path",
    errno.EPERM: "check its permissions and those of the folders above it, or use another path",
    errno.ENAMETOOLONG: "use a shorter name",
    errno.ELOOP: "a link on the path leads back to itself: fix or remove the link",
    errno.ENOSPC: "free some disk space and try again",
}
_LINK_LOOP = re.compile(r"Symlink loop from '(.*)'")  # pathlib's RuntimeError on Python 3.11 and 3.12


async def call_tool(spec: ToolSpec, context: ToolContext, arguments: dict[str, Any]) -> Any:
    """Run the tool ``spec`` with ``arguments``: every tool call, in a tool step or by an agent, goes
    through here. A file-system error (``OSError``, or the ``RuntimeError`` Python 3.11 and 3.12 raise
    for a loop of links) that escapes the tool becomes a ToolError saying what the system said, the
    path (relative to the workspace when it is in it) and what to do."""
    try:
        return await spec.fn(context, **arguments)
    except OSError as exc:
        error = exc
    except RuntimeError as exc:
        loop = _LINK_LOOP.match(str(exc))
        if loop is None:
            raise
        error = OSError(errno.ELOOP, os.strerror(errno.ELOOP), loop[1])
    said = error.strerror or str(error)
    if error.filename is not None:
        path = Path(os.fsdecode(error.filename))
        root = context.workspace.resolve()
        said += f", {path.relative_to(root) if path.is_relative_to(root) else path}"
    fix = _OS_FIXES.get(error.errno or 0, "check the path and try again")
    raise ToolError(f"{said}: {fix}") from error


def _schema(**props: tuple[str, str]) -> dict[str, Any]:
    """Build a strict object schema from ``name=(json_type, description)``."""
    return {
        "type": "object",
        "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
        "required": list(props),
        "additionalProperties": False,
    }


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n... [{len(text) - limit} characters omitted] ...\n" + text[-half:]


def kill_process_group(proc: Any) -> None:
    """SIGKILL the process group ``proc`` leads (an asyncio or a ``subprocess.Popen`` process). When
    the group cannot be signalled, ``proc`` alone is killed: it leads no group (it was started without
    its own session), or, on macOS, it has exited but is not yet reaped (os.killpg then raises
    PermissionError)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def _kill_group(proc: asyncio.subprocess.Process) -> None:
    kill_process_group(proc)
    await proc.wait()


def _process_env() -> dict[str, str]:
    """The environment for shell and run_python: this Python's environment comes first on PATH, so
    ``python``, ``pip`` and installed tools such as ``pytest`` are the ones run_python sees."""
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
    return env


async def run_process(argv: list[str], cwd: Path, timeout: float, stdin: str | None = None,
                      env: dict[str, str] | None = None) -> dict[str, Any]:
    """Run a process (``env`` adds to its environment); kill its whole process group on timeout."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=_process_env() | (env or {}),
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        out, err = await asyncio.wait_for(
            proc.communicate(stdin.encode() if stdin is not None else None), timeout
        )
    except TimeoutError:
        await _kill_group(proc)
        return {"exit_code": -1, "stdout": "", "stderr": f"timed out after {timeout:.0f}s",
                "timed_out": True}
    except BaseException:  # cancelled (e.g. a parallel sibling failed): do not leave it running
        await _kill_group(proc)
        raise
    return {
        "exit_code": proc.returncode,
        "stdout": _truncate(out.decode(errors="replace")),
        "stderr": _truncate(err.decode(errors="replace")),
        "timed_out": False,
    }


@contextlib.contextmanager
def part_file(dest: Path, suffix: str = ".part") -> Iterator[Path]:
    """A fresh, hidden, randomly named file next to ``dest`` to write the result into (made by mkstemp,
    so never a file or link someone prepared). It replaces ``dest`` whole when the block ends without
    an error and is removed otherwise. ``suffix`` ends its name (ffmpeg picks a format by it)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=suffix)
    os.close(handle)
    partial = Path(name)
    try:
        yield partial
        os.chmod(partial, 0o644)
        os.replace(partial, dest)
    finally:
        partial.unlink(missing_ok=True)


async def ask_once(context: ToolContext, model: str, prompt: str, *, system: str = "",
                   images: list[Path] | None = None, tool: str) -> str:
    """One question to ``model`` (``provider:model``), with no tools and no conversation, for a tool
    named ``tool``: the reply's text. Its tokens are added to the run's totals and the call is logged
    as a ``model_call`` event, as agent steps' calls are. Failures and the time limit
    (``context.shell_timeout``, fixed) are ToolErrors."""
    from ..providers import ProviderError, open_session  # not at the top: providers imports the tools

    started = time.time()
    try:
        session = open_session(model, system, [])
        session.add_user(prompt, images or [])
        async with asyncio.timeout(context.shell_timeout):
            reply = await session.step(allow_tools=False, schema=None)
    except ProviderError as exc:
        usage = getattr(exc, "usage", None)  # a truncated reply still cost its tokens
        if usage is not None and context.usage is not None:
            context.usage.add(model, usage)
        raise ToolError(f"asking {model} failed: {exc}: check the model name (provider:model) and the "
                        "provider's configuration and API key") from exc
    except TimeoutError:
        raise ToolError(f"{model} did not answer within {context.shell_timeout:g} s (the fixed limit for "
                        "one call): ask a shorter or simpler question, or use a faster model") from None
    if context.usage is not None:
        context.usage.add(model, reply.usage)
    if context.log is not None:
        context.log.event("model_call", path=context.step_path, model=model, tool=tool,
                          seconds=round(time.time() - started, 2), stop=reply.stop_reason, tool_calls=[],
                          input_tokens=reply.usage.input_tokens, output_tokens=reply.usage.output_tokens,
                          text=reply.text[:2000])
    return reply.text


# ------------------------------------------------------------------ custom tools
_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _annotation_schema(annotation: Any, where: str) -> dict[str, Any]:
    if annotation in _JSON_TYPES:
        return {"type": _JSON_TYPES[annotation]}
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is list and len(args) == 1:
        return {"type": "array", "items": _annotation_schema(args[0], where)}
    if origin in (typing.Union, pytypes.UnionType) and len(args) == 2 and type(None) in args:
        inner = _annotation_schema(next(a for a in args if a is not type(None)), where)
        inner["type"] = [inner["type"], "null"]
        return inner
    raise TypeError(f"{where}: unsupported parameter type {annotation!r} "
                    "(use str, int, float, bool, list[...] or Optional of these)")


def tool_from_function(name: str, fn: Callable[..., Any], *, result_type: Type | None = None,
                       description: str | None = None) -> ToolSpec:
    """Wrap a typed Python function as a tool. A parameter named ``workspace`` receives the run's
    workspace path and one named ``context`` the :class:`ToolContext`; neither is shown to the model.
    A parameter with a default may be null (the default is then used) or left out of a tool step.
    The docstring is the description unless given. The result type is ``result_type``, else the
    return annotation when it maps to a type (e.g. a TypedDict), else ``any``."""
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn)
    props: dict[str, Any] = {}
    for pname in sig.parameters:
        if pname in ("workspace", "context"):
            continue
        if pname not in hints:
            raise TypeError(f"tool '{name}': parameter '{pname}' needs a type annotation")
        props[pname] = _annotation_schema(hints[pname], f"tool '{name}'")
    optional = frozenset(p for p in props if sig.parameters[p].default is not inspect.Parameter.empty)
    defaults = {p: sig.parameters[p].default for p in sorted(optional)}
    for pname in optional:
        if "null" not in props[pname]["type"]:
            props[pname]["type"] = [props[pname]["type"], "null"]
    wants_workspace = "workspace" in sig.parameters
    wants_context = "context" in sig.parameters

    async def run(ctx: ToolContext, **kwargs: Any) -> Any:
        from ..functions import call_function

        kwargs = {k: v for k, v in kwargs.items() if not (v is None and k in optional)}  # the default
        if wants_workspace:
            kwargs["workspace"] = ctx.workspace
        if wants_context:
            kwargs["context"] = ctx
        return await call_function(fn, kwargs)

    params = {"type": "object", "properties": props, "required": list(props),
              "additionalProperties": False}
    description = description or inspect.getdoc(fn) or f"Custom tool {name}."
    return ToolSpec(name, description, params, result_type or from_annotation(hints.get("return")), run,
                    optional=optional, defaults=defaults)


def system_program(name: str, *, brew: str, apt: str, conda: str) -> str:
    """Absolute path of the program ``name``, or a ToolError saying how to install it."""
    path = shutil.which(name)
    if path is None:
        raise ToolError(
            f"'{name}' is not installed. Install it with `brew install {brew}` (macOS), "
            f"`apt-get install -y {apt}` (Debian/Ubuntu) or `conda install {conda}`."
        )
    return path


# ------------------------------------------------------------------ descriptions of tools
def first_sentence(text: str) -> str:
    """The first sentence of a description that may wrap over several lines."""
    flat = " ".join(text.split("\n\n")[0].split())
    head, dot, _ = flat.partition(". ")
    return head + dot.strip()


def schema_type_name(schema: dict[str, Any]) -> str:
    """A parameter's type as written in docs: ``string``, ``list[integer]``, ``string or number``."""
    if "anyOf" in schema:  # a cell that may be text, a number, true/false or null
        return " or ".join(schema_type_name(alt) for alt in schema["anyOf"])
    kind = schema["type"]
    kinds = [k for k in (kind if isinstance(kind, list) else [kind]) if k != "null" or kind == "null"]
    name = kinds[0]
    return f"list[{schema_type_name(schema['items'])}]" if name == "array" else name


def default_text(value: Any) -> str:
    """A parameter default as written in docs (JSON: ``"eng"``, ``8``, ``null``)."""
    try:
        return json.dumps(value)
    except TypeError:
        return repr(value)


def tool_signature(spec: ToolSpec, code: bool = False) -> str:
    """``name(param: type, opt?: type = default) -> {result fields}  [code]`` and the first sentence
    of the description; what a model needs to call the tool and use its result."""
    props = spec.parameters["properties"]
    params = ", ".join(
        f"{p}: {schema_type_name(sc)}" if p not in spec.optional
        else f"{p}?: {schema_type_name(sc)} = {default_text(spec.defaults.get(p))}"
        for p, sc in props.items())
    mark = "  [code]" if code else ""
    return f"{spec.name}({params}) -> {spec.result_type}{mark}  {first_sentence(spec.description)}"
