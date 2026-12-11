"""File tools: read, write, edit, patch and list files inside the workspace."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from ..types import INTEGER, STRING, Type, list_of, obj
from .core import ToolContext, ToolError, ToolSpec, _schema, _truncate, tool_from_function


class ReadFileResult(TypedDict):
    path: str
    content: str
    total_lines: int


class EditFileResult(TypedDict):
    path: str
    replaced: int


class ApplyPatchResult(TypedDict):
    files: list[str]


def _existing_file(context: ToolContext, path: str) -> Path:
    p = context.path(path)
    if not p.is_file():
        raise ToolError(f"no such file: {path}: check the path with list_files")
    return p


def read_file(path: str, start_line: int | None = None, end_line: int | None = None,
              *, context: ToolContext) -> ReadFileResult:
    """Read a text file from the workspace.

    ``start_line`` and ``end_line`` (1-based, inclusive) select a range; leave them out for the whole
    file. ``total_lines`` is the number of lines in the file."""
    lines = _existing_file(context, path).read_text(errors="replace").splitlines(keepends=True)
    if start_line is None and end_line is None:
        return {"path": path, "content": _truncate("".join(lines)), "total_lines": len(lines)}
    start = 1 if start_line is None else start_line
    if start < 1:
        raise ToolError(f"bad start_line {start}: lines count from 1")
    if start > len(lines):
        raise ToolError(f"start_line {start} is past the end of {path}, which has {len(lines)} lines: "
                        f"use a start_line of at most {len(lines)}")
    end = len(lines) if end_line is None else end_line
    if end < start:
        raise ToolError(f"bad line range {start}-{end}: end_line must not be before start_line")
    return {"path": path, "content": _truncate("".join(lines[start - 1:end])), "total_lines": len(lines)}


def edit_file(path: str, old: str, new: str, replace_all: bool = False, *,
              context: ToolContext) -> EditFileResult:
    """Replace exact text in a workspace file.

    ``old`` must occur exactly once unless ``replace_all`` is true, which replaces every occurrence."""
    p = _existing_file(context, path)
    if not old:
        raise ToolError("'old' is empty: give the exact text to replace")
    text = p.read_text()
    count = text.count(old)
    if count == 0 or (count > 1 and not replace_all):
        raise ToolError(f"'old' must occur exactly once in {path}; it occurs {count} times: "
                        + ("check the text, whitespace included" if count == 0 else
                           "include more surrounding text, or pass replace_all=true to replace them all"))
    p.write_text(text.replace(old, new))
    return {"path": path, "replaced": count if replace_all else 1}


@dataclass
class _Hunk:
    old_start: int
    old: list[str]
    new: list[str]
    new_ends_without_newline: bool = False


@dataclass
class _FilePatch:
    old_name: str
    new_name: str
    hunks: list[_Hunk]


_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_NO_NEWLINE = "\\ No newline at end of file"


def _parse_patch(patch: str) -> list[_FilePatch]:
    lines = patch.split("\n")  # not splitlines(): it also splits on \f, \v, \x85, U+2028 ...
    parsed: list[_FilePatch] = []
    i = 0
    while i < len(lines):
        if not (lines[i].startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ ")):
            i += 1  # "diff --git", "index" and other lines between files
            continue
        names = [line[4:].split("\t")[0].strip() for line in lines[i:i + 2]]
        file_patch = _FilePatch(names[0].removeprefix("a/"), names[1].removeprefix("b/"), [])
        i += 2
        while i < len(lines) and (header := _HUNK_HEADER.match(lines[i])):
            old_start, old_count, new_count = int(header[1]), int(header[2] or 1), int(header[3] or 1)
            hunk = _Hunk(old_start, [], [])
            i += 1
            while len(hunk.old) < old_count or len(hunk.new) < new_count or (
                    i < len(lines) and lines[i] == _NO_NEWLINE):
                if i >= len(lines):
                    raise ToolError(f"patch ends inside a hunk of {file_patch.new_name}: the hunk header "
                                    "promises more lines than the hunk has; fix the line counts")
                line, i = lines[i], i + 1
                tag, text = (line[:1] or " "), line[1:]
                if line == _NO_NEWLINE:
                    hunk.new_ends_without_newline = bool(hunk.new) and lines[i - 2][:1] != "-"
                elif tag in " -":
                    hunk.old.append(text)
                    if tag == " ":
                        hunk.new.append(text)
                elif tag == "+":
                    hunk.new.append(text)
                else:
                    raise ToolError(f"line {i} of the patch is not a hunk line (it starts with {tag!r}): "
                                    "hunk lines start with ' ', '+' or '-'")
            file_patch.hunks.append(hunk)
        if not file_patch.hunks:
            raise ToolError(f"patch for {file_patch.new_name} has no hunks: "
                            "start each with '@@ -a,b +c,d @@'")
        parsed.append(file_patch)
    if not parsed:
        raise ToolError("no files in the patch: give a unified diff with '--- a/file' and "
                        "'+++ b/file' headers")
    return parsed


def _patched_lines(text: str | None, file_patch: _FilePatch, name: str) -> tuple[list[str], bool]:
    """The lines of ``text`` (None: a new file) after the hunks, and whether the file ends in a newline."""
    lines = [] if text is None else text.split("\n")
    if lines and lines[-1] == "":  # what follows the last newline
        lines.pop()
    ends_with_newline = text is None or text.endswith("\n")
    delta = 0
    position = 0
    for number, hunk in enumerate(file_patch.hunks, 1):
        expected = hunk.old_start - (1 if hunk.old else 0) + delta
        if hunk.old:
            starts = [j for j in range(position, len(lines) - len(hunk.old) + 1)
                      if lines[j:j + len(hunk.old)] == hunk.old]
        else:  # pure insertion: after line old_start
            starts = [min(max(expected, position), len(lines))]
        if not starts:
            raise ToolError(f"hunk {number} for {name} does not match the file (expected near line "
                            f"{hunk.old_start}): read the file again and rewrite the patch from its "
                            "current text")
        start = min(starts, key=lambda j: abs(j - expected))
        lines[start:start + len(hunk.old)] = hunk.new
        position = start + len(hunk.new)
        delta += len(hunk.new) - len(hunk.old)
        if position == len(lines):
            ends_with_newline = not hunk.new_ends_without_newline
    return lines, ends_with_newline


def apply_patch(patch: str, *, context: ToolContext) -> ApplyPatchResult:
    """Apply a unified diff to workspace files, all or nothing.

    ``patch`` is standard unified diff text (as from ``git diff``): ``--- a/file`` and ``+++ b/file``
    headers each followed by ``@@ -start,count +start,count @@`` hunks. ``--- /dev/null`` creates a file
    and ``+++ /dev/null`` deletes one. If any hunk does not match, or any path leaves the workspace,
    no file is changed."""
    changes: dict[Path, str | None] = {}  # path -> new text (None: delete)
    names: dict[Path, str] = {}
    for file_patch in _parse_patch(patch):
        creating, deleting = file_patch.old_name == "/dev/null", file_patch.new_name == "/dev/null"
        if not (creating or deleting) and file_patch.old_name != file_patch.new_name:
            raise ToolError(f"patch renames {file_patch.old_name} to {file_patch.new_name}: renames are not "
                            "supported; patch the file in place")
        name = file_patch.old_name if deleting else file_patch.new_name
        p = context.path(name)
        names.setdefault(p, name)
        if creating and (p in changes and changes[p] is not None or p not in changes and p.exists()):
            raise ToolError(f"{name} already exists: patch it instead of creating it")
        if p in changes:
            text = changes[p]
        elif creating:
            text = None
        else:
            text = _existing_file(context, name).read_bytes().decode()  # read_text would turn \r into \n
        if text is None and not creating:
            raise ToolError(f"{name} is deleted earlier in the patch")
        lines, ends_with_newline = _patched_lines(None if creating else text, file_patch, name)
        if deleting and lines:
            raise ToolError(f"the patch deletes {name} but its hunks leave {len(lines)} lines: "
                            "remove every line in the hunks")
        if not deleting:
            blocker = next(a for a in p.parents if a.exists())  # the nearest folder that exists
            if not blocker.is_dir():
                raise ToolError(f"cannot create {name}: {blocker.relative_to(context.workspace.resolve())} "
                                "is a file, not a folder: choose another path")
        changes[p] = None if deleting else "\n".join(lines) + ("\n" if lines and ends_with_newline else "")
    for p, text in changes.items():
        if text is None:
            p.unlink()
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(text.encode())
    return {"files": [names[p] for p in changes]}


async def _write_file(ctx: ToolContext, path: str, content: str) -> dict[str, Any]:
    p = ctx.path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return {"path": path, "bytes": len(content.encode())}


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


TOOLS: list[ToolSpec] = [
        *(tool_from_function(fn.__name__, fn) for fn in (read_file, edit_file, apply_patch)),
        ToolSpec("write_file", "Create or overwrite a text file in the workspace.",
                 _schema(path=("string", "path relative to the workspace"),
                         content=("string", "full file contents")),
                 obj(path=STRING, bytes=INTEGER), _write_file),
        ToolSpec("list_files", "List files under a workspace directory (recursive).",
                 _schema(path=("string", "directory relative to the workspace; '.' for the root")),
                 obj(files=list_of(STRING), truncated=Type("boolean")), _list_files),
]
CODE: set[str] = set()
