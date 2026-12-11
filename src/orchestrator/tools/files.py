"""File tools: read, write, edit and list files inside the workspace."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..types import INTEGER, STRING, Type, list_of, obj
from .core import ToolContext, ToolError, ToolSpec, _schema, _truncate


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

TOOLS = [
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
]
CODE: set[str] = set()
