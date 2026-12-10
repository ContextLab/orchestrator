"""Tools that agents (and tool steps) may use.

Every file and shell tool is confined to the run's workspace directory: paths are resolved relative
to it and may not escape it. The shell and Python tools execute commands with the workspace as their
working directory; they are *not* a security sandbox, so only grant them to steps that need them
(tools are opt-in per step).
"""

from __future__ import annotations

import asyncio
import inspect
import os
import signal
import sys
import types as pytypes
import typing
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .types import ANY, INTEGER, STRING, Type, list_of, obj

MAX_OUTPUT_CHARS = 20_000


@dataclass
class ToolContext:
    workspace: Path
    shell_timeout: float = 300.0
    fetch_timeout: float = 30.0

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
    name: str
    description: str
    parameters: dict[str, Any]  # strict JSON schema (object)
    result_type: Type
    fn: Callable[..., Awaitable[Any]]  # async fn(ctx, **args)

    def definition(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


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


# ------------------------------------------------------------------- file tools
async def _read_file(ctx: ToolContext, path: str) -> dict[str, Any]:
    p = ctx.path(path)
    if not p.is_file():
        raise ToolError(f"no such file: {path}")
    text = p.read_text(errors="replace")
    return {"path": path, "content": _truncate(text, 100_000)}


async def _write_file(ctx: ToolContext, path: str, content: str) -> dict[str, Any]:
    p = ctx.path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return {"path": path, "bytes": len(content.encode())}


async def _edit_file(ctx: ToolContext, path: str, old: str, new: str) -> dict[str, Any]:
    p = ctx.path(path)
    if not p.is_file():
        raise ToolError(f"no such file: {path}")
    text = p.read_text()
    count = text.count(old)
    if count != 1:
        raise ToolError(f"'old' must occur exactly once in {path}; it occurs {count} times")
    p.write_text(text.replace(old, new, 1))
    return {"path": path, "replaced": 1}


async def _list_files(ctx: ToolContext, path: str) -> dict[str, Any]:
    root = ctx.path(path or ".")
    if not root.is_dir():
        raise ToolError(f"not a directory: {path}")
    skip = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv"}
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip)
        for name in sorted(filenames):
            files.append(str((Path(dirpath) / name).relative_to(ctx.workspace.resolve())))
            if len(files) >= 1000:
                return {"files": files, "truncated": True}
    return {"files": files, "truncated": False}


# ------------------------------------------------------------------ process tools
async def _kill_group(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await proc.wait()


def _process_env() -> dict[str, str]:
    """The environment for shell and run_python: this Python's environment comes first on PATH, so
    ``python``, ``pip`` and installed tools such as ``pytest`` are the ones run_python sees."""
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
    return env


async def run_process(argv: list[str], cwd: Path, timeout: float, stdin: str | None = None
                      ) -> dict[str, Any]:
    """Run a process; kill its whole process group on timeout."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=_process_env(),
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


async def _shell(ctx: ToolContext, command: str) -> dict[str, Any]:
    return await run_process(["/bin/sh", "-c", command], ctx.workspace, ctx.shell_timeout)


async def _run_python(ctx: ToolContext, code: str) -> dict[str, Any]:
    return await run_process([sys.executable, "-"], ctx.workspace, ctx.shell_timeout, stdin=code)


# --------------------------------------------------------------------- web tools
async def _web_search(ctx: ToolContext, query: str, max_results: int) -> dict[str, Any]:
    from ddgs import DDGS

    def search() -> list[dict[str, Any]]:
        return list(DDGS().text(query, max_results=max(1, min(max_results, 20))))

    try:
        hits = await asyncio.to_thread(search)
    except Exception as exc:  # the search backend raises its own exception types
        if "no results found" in str(exc).lower():
            return {"results": []}  # an answer, not a failure: the pipeline decides what to do
        raise ToolError(f"search failed: {type(exc).__name__}: {exc}") from exc
    results = []
    for hit in hits:
        url = hit.get("href") or hit.get("url") or ""
        if url.startswith(("http://", "https://")):
            results.append({"title": hit.get("title", ""), "url": url, "snippet": hit.get("body", "")})
    return {"results": results}


_USER_AGENT = "Mozilla/5.0 (compatible; orchestrator-pipeline/2.0)"


# content types that are text even though they are not text/*: JSON and XML APIs (Atom, RSS), CSV, YAML
_TEXT_LIKE = ("json", "xml", "csv", "yaml", "javascript")


async def _web_fetch(ctx: ToolContext, url: str) -> dict[str, Any]:
    import httpx
    from bs4 import BeautifulSoup

    if not url.startswith(("http://", "https://")):
        raise ToolError("url must start with http:// or https://")
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=ctx.fetch_timeout,
                                     headers={"User-Agent": _USER_AGENT}) as client:
            resp = await client.get(url)
    except httpx.HTTPError as exc:
        raise ToolError(f"fetch failed: {type(exc).__name__}: {exc}") from exc
    content_type = resp.headers.get("content-type", "")
    if "html" in content_type:
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        title = soup.title.get_text(strip=True) if soup.title else ""
        text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    elif content_type.startswith("text/") or any(k in content_type for k in _TEXT_LIKE):
        title, text = "", resp.text
    else:
        title, text = "", f"[non-text content: {content_type}, {len(resp.content)} bytes]"
    return {"url": str(resp.url), "status": resp.status_code, "title": title,
            "text": _truncate(text, 40_000)}


CODE_TOOLS = frozenset({"shell", "run_python"})  # tools that run arbitrary code as the user

PROCESS_RESULT = obj(exit_code=INTEGER, stdout=STRING, stderr=STRING, timed_out=Type("boolean"))

BUILTIN_TOOLS: dict[str, ToolSpec] = {
    t.name: t
    for t in [
        ToolSpec("read_file", "Read a text file from the workspace.",
                 _schema(path=("string", "path relative to the workspace")),
                 obj(path=STRING, content=STRING), _read_file),
        ToolSpec("write_file", "Create or overwrite a text file in the workspace.",
                 _schema(path=("string", "path relative to the workspace"),
                         content=("string", "full file contents")),
                 obj(path=STRING, bytes=INTEGER), _write_file),
        ToolSpec("edit_file", "Replace one exact occurrence of 'old' with 'new' in a workspace file.",
                 _schema(path=("string", "path relative to the workspace"),
                         old=("string", "exact text to replace; must occur exactly once"),
                         new=("string", "replacement text")),
                 obj(path=STRING, replaced=INTEGER), _edit_file),
        ToolSpec("list_files", "List files under a workspace directory (recursive).",
                 _schema(path=("string", "directory relative to the workspace; '.' for the root")),
                 obj(files=list_of(STRING), truncated=Type("boolean")), _list_files),
        ToolSpec("shell", "Run a shell command in the workspace directory. Returns exit code and output.",
                 _schema(command=("string", "the command line to run with /bin/sh")),
                 PROCESS_RESULT, _shell),
        ToolSpec("run_python", "Run a Python program (given as source code) in the workspace directory.",
                 _schema(code=("string", "Python source code")),
                 PROCESS_RESULT, _run_python),
        ToolSpec("web_search", "Search the web (DuckDuckGo). Returns titles, URLs and snippets.",
                 _schema(query=("string", "search query"),
                         max_results=("integer", "number of results, 1-20")),
                 obj(results=list_of(obj(title=STRING, url=STRING, snippet=STRING))), _web_search),
        ToolSpec("web_fetch", "Fetch a web page and return its readable text.",
                 _schema(url=("string", "absolute http(s) URL")),
                 obj(url=STRING, status=INTEGER, title=STRING, text=STRING), _web_fetch),
    ]
}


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


def tool_from_function(name: str, fn: Callable[..., Any]) -> ToolSpec:
    """Wrap a typed Python function as a tool. A parameter named ``workspace`` receives the run's
    workspace path and is not shown to the model. The docstring is the tool description."""
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn)
    props: dict[str, Any] = {}
    for pname in sig.parameters:
        if pname == "workspace":
            continue
        if pname not in hints:
            raise TypeError(f"tool '{name}': parameter '{pname}' needs a type annotation")
        props[pname] = _annotation_schema(hints[pname], f"tool '{name}'")
    wants_workspace = "workspace" in sig.parameters

    async def run(ctx: ToolContext, **kwargs: Any) -> Any:
        from .functions import call_function

        if wants_workspace:
            kwargs["workspace"] = ctx.workspace
        return await call_function(fn, kwargs)

    params = {"type": "object", "properties": props, "required": list(props),
              "additionalProperties": False}
    description = inspect.getdoc(fn) or f"Custom tool {name}."
    return ToolSpec(name, description, params, ANY, run)
