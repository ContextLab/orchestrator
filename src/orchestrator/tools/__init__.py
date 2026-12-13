"""Tools that agents (and tool steps) may use.

Every file and shell tool is confined to the run's workspace directory: paths are resolved relative
to it and may not escape it. The shell and Python tools execute commands with the workspace as their
working directory; they are *not* a security sandbox, so only grant them to steps that need them
(tools are opt-in per step).

Each category module exposes ``TOOLS`` (its tool specs) and ``CODE`` (the names of those that run
arbitrary code as the user); this package assembles them into one registry.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

from ..functions import FunctionLoadError, FunctionMissing, load_function
from . import (
    data,
    dev,
    devices,
    documents,
    files,
    hf,
    images,
    media,
    memory,
    models,
    people,
    process,
    research,
    shell,
    util,
    vcs,
    web,
)
from .core import ToolContext, ToolError, ToolSpec, call_tool, tool_from_function

if TYPE_CHECKING:
    from ..spec import Pipeline

_MODULES = (data, dev, devices, documents, files, hf, images, media, memory, models, people, process,
            research, shell, util, vcs, web)


def assemble(groups: dict[str, list[ToolSpec]]) -> dict[str, ToolSpec]:
    """One registry from per-module tool lists; a name used twice is a programming error."""
    registry: dict[str, ToolSpec] = {}
    for module_name, tools in groups.items():
        for tool in tools:
            if tool.name in registry:
                raise RuntimeError(f"duplicate tool name '{tool.name}' in {module_name}")
            registry[tool.name] = tool
    return registry


BUILTIN_TOOLS = assemble({m.__name__: m.TOOLS for m in _MODULES})

CODE_TOOLS = frozenset().union(*(m.CODE for m in _MODULES))  # tools that run arbitrary code as the user

USER_TOOLS_DIR = Path(".config/orchestrator/tools")  # under the home folder


def tool_folders(base_dir: Path) -> list[Path]:
    """The folders searched for saved tools, in order: ``<base_dir>/tools`` (``base_dir`` is the
    pipeline's folder) and ``~/.config/orchestrator/tools``."""
    return [base_dir / "tools", Path.home() / USER_TOOLS_DIR]


def saved_tools(base_dir: Path) -> list[tuple[str, Path, str]]:
    """``(name, file, first docstring line)`` for every saved tool in :func:`tool_folders`, in search
    order: a ``<name>.py`` file defining a function ``<name>``. Files are parsed, not imported."""
    found = []
    for folder in tool_folders(base_dir):
        for path in sorted(folder.glob("*.py")):
            try:
                tree = ast.parse(path.read_text())
            except (SyntaxError, UnicodeDecodeError):
                continue
            fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
                       and n.name == path.stem), None)
            if fn is not None:
                found.append((path.stem, path, (ast.get_docstring(fn) or "").partition("\n")[0]))
    return found


def resolve_tool(name: str, pipeline: Pipeline, mcp_tools: dict[str, ToolSpec] | None = None) -> ToolSpec:
    """The tool a pipeline means by ``name``: a built-in, an entry in its ``tools:`` map, a saved tool
    ``<pipeline folder>/tools/<name>.py`` or one in ``~/.config/orchestrator/tools`` (searched in that
    order), or ``<server>.<tool>`` for a server listed under ``mcp:`` (found in ``mcp_tools``, the
    tools of the pipeline's servers). A saved tool file defines a function with the same name as the
    file. A map entry or saved file named like a built-in is refused, never used in its place."""
    server, dot, tool = name.partition(".")
    if dot and server in pipeline.mcp:
        mcp_tools = mcp_tools or {}
        if name not in mcp_tools:
            listed = sorted(n.partition(".")[2] for n in mcp_tools if n.partition(".")[0] == server)
            raise FunctionLoadError(f"MCP server '{server}' has no tool '{tool}' "
                                    f"(its tools: {', '.join(listed) or 'none'})")
        return mcp_tools[name]
    folders = tool_folders(pipeline.base_dir)
    saved = [f / f"{name}.py" for f in folders if name.isidentifier() and (f / f"{name}.py").is_file()]
    if name in BUILTIN_TOOLS:
        if name in pipeline.tools or saved:
            where = f" ({saved[0]})" if saved else ""
            raise FunctionLoadError(f"'{name}' is a built-in tool; choose another name{where}")
        return BUILTIN_TOOLS[name]
    if name in pipeline.tools:
        return tool_from_function(name, load_function(pipeline.tools[name], pipeline.base_dir))
    if saved:
        try:
            return tool_from_function(name, load_function(f"{name}.py:{name}", saved[0].parent))
        except FunctionMissing as exc:
            raise FunctionLoadError(f"saved tool file {saved[0]} must define a function named "
                                    f"'{name}' (the file name)") from exc
    searched = ["built-in tools", "the pipeline's 'tools:' map", *(str(f) for f in folders),
                "the servers under 'mcp:' (as <server>.<tool>)"]
    raise FunctionLoadError(f"unknown tool '{name}' (searched: {', '.join(searched)}; "
                            f"built-in tools: {', '.join(sorted(BUILTIN_TOOLS))})")


__all__ = ["BUILTIN_TOOLS", "assemble", "resolve_tool", "saved_tools", "tool_folders", "CODE_TOOLS",
           "ToolContext", "ToolError", "ToolSpec", "call_tool", "tool_from_function"]
