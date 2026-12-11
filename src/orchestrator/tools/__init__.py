"""Tools that agents (and tool steps) may use.

Every file and shell tool is confined to the run's workspace directory: paths are resolved relative
to it and may not escape it. The shell and Python tools execute commands with the workspace as their
working directory; they are *not* a security sandbox, so only grant them to steps that need them
(tools are opt-in per step).

Each category module exposes ``TOOLS`` (its tool specs) and ``CODE`` (the names of those that run
arbitrary code as the user); this package assembles them into one registry.
"""

from __future__ import annotations

from . import files, memory, shell, web
from .core import ToolContext, ToolError, ToolSpec, tool_from_function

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

__all__ = ["BUILTIN_TOOLS", "assemble", "CODE_TOOLS", "ToolContext", "ToolError", "ToolSpec",
           "tool_from_function"]
