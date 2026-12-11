"""Tools that agents (and tool steps) may use.

Every file and shell tool is confined to the run's workspace directory: paths are resolved relative
to it and may not escape it. The shell and Python tools execute commands with the workspace as their
working directory; they are *not* a security sandbox, so only grant them to steps that need them
(tools are opt-in per step).

Each category module exposes ``TOOLS`` (its tool specs) and ``CODE`` (the names of those that run
arbitrary code as the user); this package assembles them into one registry.
"""

from __future__ import annotations

from . import files, shell, web
from .core import (
    MAX_OUTPUT_CHARS,
    ToolContext,
    ToolError,
    ToolSpec,
    run_process,
    tool_from_function,
)

_MODULES = (files, shell, web)

BUILTIN_TOOLS: dict[str, ToolSpec] = {}
for _module in _MODULES:
    for _tool in _module.TOOLS:
        if _tool.name in BUILTIN_TOOLS:
            raise RuntimeError(f"duplicate tool name '{_tool.name}' in {_module.__name__}")
        BUILTIN_TOOLS[_tool.name] = _tool

CODE_TOOLS = frozenset().union(*(m.CODE for m in _MODULES))  # tools that run arbitrary code as the user

__all__ = ["BUILTIN_TOOLS", "CODE_TOOLS", "MAX_OUTPUT_CHARS", "ToolContext", "ToolError", "ToolSpec",
           "run_process", "tool_from_function"]
