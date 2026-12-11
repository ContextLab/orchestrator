"""Tools that agents (and tool steps) may use.

Every file and shell tool is confined to the run's workspace directory: paths are resolved relative
to it and may not escape it. The shell and Python tools execute commands with the workspace as their
working directory; they are *not* a security sandbox, so only grant them to steps that need them
(tools are opt-in per step).

Each category module exposes ``TOOLS`` (its tool specs) and ``CODE`` (the names of those that run
arbitrary code as the user); this package assembles them into one registry.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..functions import FunctionLoadError, load_function
from . import files, memory, shell, web
from .core import ToolContext, ToolError, ToolSpec, tool_from_function

if TYPE_CHECKING:
    from ..spec import Pipeline

_MODULES = (files, memory, shell, web)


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


def resolve_tool(name: str, pipeline: Pipeline) -> ToolSpec:
    """The tool a pipeline means by ``name``: a built-in, an entry in its ``tools:`` map, a saved tool
    ``<pipeline folder>/tools/<name>.py`` or one in ``~/.config/orchestrator/tools`` (searched in that
    order). A saved tool file defines a function with the same name as the file."""
    if name in pipeline.tools:
        if name in BUILTIN_TOOLS:
            raise FunctionLoadError(f"'{name}' is a built-in tool; choose another name")
        return tool_from_function(name, load_function(pipeline.tools[name], pipeline.base_dir))
    if name in BUILTIN_TOOLS:
        return BUILTIN_TOOLS[name]
    folders = [pipeline.base_dir / "tools", Path.home() / USER_TOOLS_DIR]
    if name.isidentifier():
        for folder in folders:
            path = folder / f"{name}.py"
            if path.is_file():
                try:
                    return tool_from_function(name, load_function(f"{name}.py:{name}", folder))
                except FunctionLoadError as exc:
                    if str(exc).startswith(f"'{name}' is not a function"):
                        raise FunctionLoadError(
                            f"saved tool file {path} must define a function named '{name}' "
                            f"(the file name)") from exc
                    raise
    searched = ["built-in tools", "the pipeline's 'tools:' map", *(str(f) for f in folders)]
    raise FunctionLoadError(f"unknown tool '{name}' (searched: {', '.join(searched)})")


__all__ = ["BUILTIN_TOOLS", "assemble", "resolve_tool", "CODE_TOOLS", "ToolContext", "ToolError", "ToolSpec",
           "tool_from_function"]
