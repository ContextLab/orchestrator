"""Process tools: run a shell command or a Python program in the workspace."""

from __future__ import annotations

import sys
from typing import Any

from ..types import INTEGER, STRING, Type, obj
from .core import ToolContext, ToolSpec, _schema, run_process


async def _shell(ctx: ToolContext, command: str) -> dict[str, Any]:
    return await run_process(["/bin/sh", "-c", command], ctx.workspace, ctx.shell_timeout)


async def _run_python(ctx: ToolContext, code: str) -> dict[str, Any]:
    return await run_process([sys.executable, "-"], ctx.workspace, ctx.shell_timeout, stdin=code)

PROCESS_RESULT = obj(exit_code=INTEGER, stdout=STRING, stderr=STRING, timed_out=Type("boolean"))

TOOLS = [
        ToolSpec("shell", "Run a shell command in the workspace directory. Returns exit code and output.",
                 _schema(command=("string", "the command line to run with /bin/sh")),
                 PROCESS_RESULT, _shell),
        ToolSpec("run_python", "Run a Python program (given as source code) in the workspace directory.",
                 _schema(code=("string", "Python source code")),
                 PROCESS_RESULT, _run_python),
]
CODE = {"shell", "run_python"}  # tools that run arbitrary code as the user
