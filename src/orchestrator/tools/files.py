"""File tools: read, write, edit, patch and list files inside the workspace."""

from __future__ import annotations

import errno
import mimetypes
import os
import re
import shutil
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

from ..types import INTEGER, STRING, Type, list_of, obj
from .core import MAX_OUTPUT_CHARS, ToolContext, ToolError, ToolSpec, _schema, tool_from_function


class ReadFileResult(TypedDict):
    path: str
    content: str
    total_lines: int
    truncated: bool


class EditFileResult(TypedDict):
    path: str
    replaced: int


class ApplyPatchResult(TypedDict):
    files: list[str]


class FindFilesResult(TypedDict):
    files: list[str]
    truncated: bool


class SearchMatch(TypedDict):
    file: str
    line: int
    text: str
    before: list[str]
    after: list[str]


class SearchFilesResult(TypedDict):
    matches: list[SearchMatch]
    truncated: bool


class MoveCopyResult(TypedDict):
    src: str
    dst: str


class DeleteFileResult(TypedDict):
    path: str


class FileInfoResult(TypedDict):
    path: str
    size: int
    modified: str
    is_dir: bool
    mime: str


MAX_FOUND_FILES = 1000
MAX_SEARCH_FILE_BYTES = 10_000_000  # larger files are not searched
MAX_MATCH_TEXT_CHARS = 500  # a matching line is cut to this
MAX_CONTEXT_LINES = 20
_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv"}
_WALK_SKIP_DIRS = _SKIP_DIRS | {".scratch"}


# ------------------------------------------------------------------ paths a tool is given
# (os.stat, not Path.exists or is_file: on Python 3.11 and 3.12 those raise PermissionError for a file in
# a folder that cannot be entered, and on 3.13 and later they return False, as if nothing were there)
def _cannot(context: ToolContext, name: str, doing: str, exc: OSError, root: Path | None = None) -> ToolError:
    """The error for the path ``name`` (in the workspace, or in ``root``) that cannot be read, written,
    moved or deleted (``doing``) because of ``exc``; a folder above it or a file or folder inside it
    that caused it is named too."""
    reason = (exc.strerror or str(exc)).lower()
    base = (root or context.workspace).resolve()
    target = (base / name).resolve()
    if exc.filename is not None:
        culprit = Path(os.path.abspath(exc.filename))
        if base in culprit.parents and (culprit in target.parents or target in culprit.parents):
            reason += f": {culprit.relative_to(base)}"
    return ToolError(f"{name} cannot be {doing} ({reason}): check its permissions and those of the "
                     "folders above it")


def _stat_or_none(p: Path) -> os.stat_result | None:
    """``p``'s status (links followed), or None when nothing is there; OSError when that cannot be
    found out (a folder above it cannot be entered)."""
    try:
        return p.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _lookup(context: ToolContext, p: Path, name: str, doing: str = "read") -> os.stat_result | None:
    """``_stat_or_none(p)``, with a ToolError for the workspace path ``name`` in place of OSError."""
    try:
        return _stat_or_none(p)
    except OSError as exc:
        raise _cannot(context, name, doing, exc) from None


def _folder_entries(folder: Path) -> list[os.DirEntry[str]]:
    """The entries of ``folder``; OSError when it cannot be listed or cannot be entered (its files then
    cannot be read; looking up ``folder/.`` needs the right to enter it)."""
    os.stat(os.path.join(folder, "."))
    with os.scandir(folder) as entries:
        return list(entries)


def _readable(context: ToolContext, p: Path, name: str) -> Path:
    """``p`` (which exists) when it can be read: a file opened, a folder listed and entered; else a
    ToolError."""
    try:
        if p.is_dir():
            _folder_entries(p)
        else:
            os.close(os.open(p, os.O_RDONLY | os.O_NONBLOCK))  # (no wait for a writer to a pipe)
    except OSError as exc:
        raise _cannot(context, name, "read", exc) from None
    return p


def _existing_path(context: ToolContext, path: str) -> Path:
    """The workspace file or folder ``path``, which must exist (it need not be readable)."""
    p = context.path(path)
    if _lookup(context, p, path) is None:
        raise ToolError(f"no such file or folder: {path}: check the path with find_files")
    return p


def _existing_file(context: ToolContext, path: str) -> Path:
    """The workspace file ``path``, which must exist and be readable."""
    p = context.path(path)
    found = _lookup(context, p, path)
    if found is None or not stat.S_ISREG(found.st_mode):
        raise ToolError(f"no such file: {path}: check the path with list_files")
    return _readable(context, p, path)


def _output_path(context: ToolContext, name: str, *, folder: bool = False, in_place: bool = False,
                 format_by_name: bool = False) -> Path:
    """The workspace path ``name`` a tool will write: a file, or with ``folder`` a folder to write files
    into (made if needed). A ToolError when it is a folder (with ``folder``: a file), when a file is in
    the way of the folders to make for it, or when it cannot be written: a file is written through a
    new file next to it, so the folder it goes in, or the nearest one above that exists, must allow
    writing; with ``in_place`` an existing file is written itself, so it must allow writing. With
    ``format_by_name`` (the tool picks the format by ``name``'s extension), ``name`` may not be a link
    to a file with another extension, which would be written in a format its name does not say."""
    p = context.path(name)
    if format_by_name and p.suffix.lower() != Path(name).suffix.lower():
        raise ToolError(f"{name} is a link to {p.relative_to(context.workspace.resolve())}, whose extension "
                        "is not the one that picks the format: give the name of the file itself, or another "
                        "name")
    found = _lookup(context, p, name, "written")
    if found is not None and stat.S_ISDIR(found.st_mode) != folder:
        raise ToolError(f"{name} is a file, not a folder: give a folder name" if folder else
                        f"{name} is a folder: give a file name")
    if found is not None and (folder or in_place):
        target = p
    else:
        target = next(a for a in p.parents if _lookup(context, a, name, "written") is not None)
        if not target.is_dir():
            raise ToolError(f"cannot create {name}: {target.relative_to(context.workspace.resolve())} is a "
                            "file, not a folder: choose another path")
    if not os.access(target, os.W_OK | (os.X_OK if target.is_dir() else 0)):
        raise _cannot(context, name, "written", PermissionError(errno.EACCES, os.strerror(errno.EACCES),
                                                                str(target)))
    return p


def _read_utf8(p: Path, name: str) -> str:
    try:
        return p.read_bytes().decode()  # read_text would turn \r into \n
    except UnicodeDecodeError:
        raise ToolError(f"{name} is not UTF-8 text: use a different tool for binary or differently "
                        "encoded files") from None


def read_file(path: str, start_line: int | None = None, end_line: int | None = None,
              *, context: ToolContext) -> ReadFileResult:
    """Read a text file from the workspace.

    ``start_line`` and ``end_line`` (1-based, inclusive) select a range; leave them out for the whole
    file. ``total_lines`` is the number of lines in the file. At most 20,000 characters are returned
    (not counting the newline that ends the last line); ``truncated`` is true when the selection was
    longer, and the content then ends with a note saying which line to read on from (a line that
    does not fit is left out whole, so reading on from it repeats nothing); when the first selected
    line alone is longer than the limit, its first 20,000 characters are returned and the note says
    so, as read_file cannot return the rest of that line, and, if a line follows, that a
    ``start_line`` one past it reads the lines after it. Line ends ``\\r\\n`` and ``\\r`` are
    returned as ``\\n``."""
    p = _existing_file(context, path)
    start = 1 if start_line is None else start_line
    if start < 1:
        raise ToolError(f"bad start_line {start}: lines count from 1")
    if end_line is not None and end_line < start:
        raise ToolError(f"bad line range {start}-{end_line}: end_line must not be before start_line")
    parts: list[str] = []
    size = 0
    cut = 0  # the line the selection was cut in (0: not cut)
    line_from = 0  # where in parts the line being read begins
    total = 0
    # streamed, so a few lines of a huge file never load all of it; newline=None splits lines on
    # \n, \r\n and \r, as read_text does
    with p.open(errors="replace", newline=None) as f:
        at_line_start = True
        # (a line split into pieces is read to its end, so a cut inside line end_line is noticed)
        while not cut and (end_line is None or total < end_line or not at_line_start):
            piece = f.readline(MAX_OUTPUT_CHARS)  # a bounded piece of one line
            if not piece:
                break
            starts_line = at_line_start
            total += at_line_start
            at_line_start = piece.endswith("\n")
            if total >= start:
                if starts_line:
                    line_from = len(parts)
                room = max(MAX_OUTPUT_CHARS - size, 0)
                # past the limit only a newline that ends the line being read is kept (the line is
                # whole); a line that starts with no room left, blank or not, is cut
                if len(piece.rstrip("\n")) > room or (starts_line and room == 0):
                    cut = total
                    if cut > start:  # left out whole, so reading on from it returns no text twice
                        del parts[line_from:]
                    else:  # the first line alone is too long: its first part is all read_file gives
                        parts.append(piece[:room])
                else:
                    parts.append(piece)
                    size += len(piece)
        # the rest of the file is only counted, a block at a time
        while block := f.read(1 << 20):
            total += at_line_start + block.count("\n") - block.endswith("\n")
            at_line_start = block.endswith("\n")
    if start > total and (start_line is not None or end_line is not None):
        raise ToolError(f"start_line {start} is past the end of {path}, which has {total} lines: "
                        f"use a start_line of at most {total}")
    content = "".join(parts)
    if cut:
        content += (f"\n... [truncated at {MAX_OUTPUT_CHARS} characters: read on with start_line "
                    f"{cut}] ..." if cut > start else
                    f"\n... [truncated: line {cut} alone is longer than {MAX_OUTPUT_CHARS} characters "
                    "and read_file cannot return the rest of it"
                    + (f"; start_line {cut + 1} reads the lines after it" if cut < total else "")
                    + ", and shell or run_python, where the step has them, can read it in pieces] ...")
    return {"path": path, "content": content, "total_lines": total, "truncated": bool(cut)}


def edit_file(path: str, old: str, new: str, replace_all: bool = False, *,
              context: ToolContext) -> EditFileResult:
    """Replace exact text in a workspace file.

    ``old`` must occur exactly once unless ``replace_all`` is true, which replaces every occurrence."""
    p = _existing_file(context, path)
    if not old:
        raise ToolError("'old' is empty: give the exact text to replace")
    text = _read_utf8(p, path)
    count = text.count(old)
    if count == 0 or (count > 1 and not replace_all):
        raise ToolError(f"'old' must occur exactly once in {path}; it occurs {count} times: "
                        + ("check the text, whitespace included" if count == 0 else
                           "include more surrounding text, or pass replace_all=true to replace them all"))
    _output_path(context, path, in_place=True)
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
        if creating and (p in changes and changes[p] is not None
                         or p not in changes and _lookup(context, p, name, "written") is not None):
            raise ToolError(f"{name} already exists: patch it instead of creating it")
        if p in changes:
            text = changes[p]
        elif creating:
            text = None
        else:
            text = _read_utf8(_existing_file(context, name), name)
        if text is None and not creating:
            raise ToolError(f"{name} is deleted earlier in the patch")
        lines, ends_with_newline = _patched_lines(None if creating else text, file_patch, name)
        if deleting and lines:
            raise ToolError(f"the patch deletes {name} but its hunks leave {len(lines)} lines: "
                            "remove every line in the hunks")
        # nothing is changed until every file is known to be writable (deleting a file: its folder)
        _output_path(context, name, in_place=not (creating or deleting))
        changes[p] = None if deleting else "\n".join(lines) + ("\n" if lines and ends_with_newline else "")
    for p, text in changes.items():
        if text is None:
            p.unlink()
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(text.encode())
    return {"files": [names[p] for p in changes]}


def _walk_files(context: ToolContext, root: Path,
                skipped: list[Path] | None = None) -> Iterator[tuple[Path, str]]:
    """Every file under ``root`` (or ``root`` itself, a file) in path order, with its workspace-relative
    name. Skips ``.scratch``, VCS and cache folders, never descends a symlinked folder and skips
    symlinks that lead out of the workspace or cannot be followed (a loop of links). A file that cannot
    be read and a folder that cannot be listed or entered are skipped, and added to ``skipped`` when
    that is given. ``root`` itself is the caller's to check."""
    base = context.workspace.resolve()
    if root.is_file():
        yield root, str(root.relative_to(base))
        return
    try:  # (follow_symlinks=False: a link that loops must not stop the listing; links are not descended)
        entries = sorted(_folder_entries(root),
                         key=lambda e: e.name + ("/" if e.is_dir(follow_symlinks=False) else ""))
    except OSError:
        if skipped is not None:
            skipped.append(root)
        return
    for entry in entries:
        p = Path(entry.path)
        if entry.is_symlink():
            try:  # a loop raises OSError (is_dir) or, on Python 3.11 and 3.12, RuntimeError (resolve)
                if entry.is_dir() or base not in p.resolve().parents:
                    continue
            except (OSError, RuntimeError):
                continue
        elif entry.is_dir():
            if entry.name not in _WALK_SKIP_DIRS:
                yield from _walk_files(context, p, skipped)
            continue
        if entry.is_file():
            if not os.access(p, os.R_OK):
                if skipped is not None:
                    skipped.append(p)
                continue
            yield p, str(p.relative_to(base))


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """A glob as a regex on '/'-separated paths: ``*`` and ``?`` stay within a name, ``**`` spans folders,
    ``[...]`` is a character class. (``glob.translate`` needs Python 3.13.)"""
    out, i = "", 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif c == "*":
            out, i = out + "[^/]*", i + 1
        elif c == "?":
            out, i = out + "[^/]", i + 1
        elif c == "[" and (end := pattern.find("]", i + 2)) != -1:
            body = pattern[i + 1:end]
            body = "^" + body[1:] if body[0] in "!^" else body
            out, i = out + "[" + body.replace("\\", "\\\\") + "]", end + 1
        else:
            out, i = out + re.escape(c), i + 1
    return re.compile(out + r"\Z")


def find_files(pattern: str, path: str = ".", *, context: ToolContext) -> FindFilesResult:
    """Find files by glob pattern, e.g. ``**/*.py``, under a workspace folder.

    The pattern is matched against each file's path relative to ``path``; ``**`` spans folders. Returns
    workspace-relative paths in sorted order (at most 1000 and 20 000 characters;
    ``truncated`` says there were more). Files that cannot be read and folders that cannot be listed or
    entered are skipped; ``path`` itself must be a folder that can be listed and entered."""
    root = _readable(context, _existing_path(context, path), path)
    if not root.is_dir():
        raise ToolError(f"not a directory: {path}: give a folder to search in")
    regex = _glob_regex(pattern)
    files: list[str] = []
    size = 0
    for p, name in _walk_files(context, root):
        if regex.match(p.relative_to(root).as_posix()):
            if len(files) == MAX_FOUND_FILES or size + len(name) > MAX_OUTPUT_CHARS:
                return {"files": files, "truncated": True}
            files.append(name)
            size += len(name)
    return {"files": files, "truncated": False}


def _clip(line: str) -> str:
    return line if len(line) <= MAX_MATCH_TEXT_CHARS else line[:MAX_MATCH_TEXT_CHARS] + "..."


def search_files(pattern: str, path: str = ".", include: str | None = None, context_lines: int = 0,
                 names_only: bool = False, max_matches: int = 200, *,
                 context: ToolContext) -> SearchFilesResult:
    """Search file contents for a regular expression (Python syntax), line by line.

    ``include`` is a glob on file names (e.g. ``*.py``). ``context_lines`` adds that many lines before
    and after each match. ``names_only`` gives one match per file (its first). At most ``max_matches``
    matches come back (``context_lines`` at most 20, and about 20 000 characters in all), and ``truncated``
    says there were more. Binary, non-UTF-8, over-10 MB and unreadable files, and folders that cannot
    be listed or entered, are skipped; ``path`` itself, a file or a folder, must be one that can be read
    (a folder: listed and entered)."""
    try:
        regex = re.compile(pattern)
    except re.error as e:
        raise ToolError(f"'{pattern}' is not a valid regular expression ({e}): fix the pattern") from None
    if max_matches < 1:
        raise ToolError(f"bad max_matches {max_matches}: use at least 1")
    if not 0 <= context_lines <= MAX_CONTEXT_LINES:
        raise ToolError(f"bad context_lines {context_lines}: use 0 to {MAX_CONTEXT_LINES}")
    include_regex = _glob_regex(include) if include else None
    matches: list[SearchMatch] = []
    size = 0
    root = _readable(context, _existing_path(context, path), path)
    for p, name in _walk_files(context, root):
        if include_regex and not include_regex.match(p.name):
            continue
        try:
            if p.stat().st_size > MAX_SEARCH_FILE_BYTES:
                continue
            data = p.read_bytes()
        except OSError:  # cannot be read after all (it changed during the search): skipped
            continue
        if b"\0" in data[:8192]:
            continue
        try:
            lines = data.decode().split("\n")
        except UnicodeDecodeError:
            continue
        if lines[-1] == "":
            lines.pop()
        for number, line in enumerate(lines):
            if regex.search(line):
                match: SearchMatch = {
                    "file": name, "line": number + 1, "text": _clip(line.rstrip("\r")),
                    "before": [_clip(x.rstrip("\r")) for x in lines[max(0, number - context_lines):number]],
                    "after": [_clip(x.rstrip("\r")) for x in lines[number + 1:number + 1 + context_lines]]}
                match_size = len(name) + len(match["text"]) + sum(map(len, match["before"] + match["after"]))
                if len(matches) == max_matches or (matches and size + match_size > MAX_OUTPUT_CHARS):
                    return {"matches": matches, "truncated": True}
                matches.append(match)
                size += match_size
                if names_only:
                    break
    return {"matches": matches, "truncated": False}


def _inside_path(context: ToolContext, path: str) -> Path:
    p = _existing_path(context, path)
    if p == context.workspace.resolve():
        raise ToolError("that is the workspace itself: name a file or folder inside it")
    return p


def _free_destination(context: ToolContext, src: str, dst: str) -> Path:
    d = context.path(dst)
    if _lookup(context, d, dst, "written") is not None:
        raise ToolError(f"{dst} already exists: choose another destination, or delete it first")
    if d == context.workspace.resolve() or d.is_relative_to(context.path(src)):
        raise ToolError(f"cannot put {dst} inside {src}: choose a destination outside it")
    return _output_path(context, dst)


def move_file(src: str, dst: str, *, context: ToolContext) -> MoveCopyResult:
    """Move or rename a file or folder inside the workspace. ``dst`` must not exist; its folders are
    created."""
    s = _inside_path(context, src)
    d = _free_destination(context, src, dst)
    d.parent.mkdir(parents=True, exist_ok=True)
    try:  # (taking it out of its folder needs that folder to allow writing)
        shutil.move(s, d)
    except OSError as exc:
        raise _cannot(context, src, "moved", exc) from None
    return {"src": src, "dst": dst}


def copy_file(src: str, dst: str, *, context: ToolContext) -> MoveCopyResult:
    """Copy a file inside the workspace. ``dst`` must not exist; its folders are created."""
    s = _inside_path(context, src)
    if s.is_dir():
        raise ToolError(f"{src} is a folder: copy_file copies single files; copy its files one by one")
    _readable(context, s, src)
    d = _free_destination(context, src, dst)
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(s, d)
    return {"src": src, "dst": dst}


def delete_file(path: str, recursive: bool = False, *, context: ToolContext) -> DeleteFileResult:
    """Delete a file, or a folder with ``recursive=true`` (with everything in it)."""
    p = _inside_path(context, path)
    try:
        if p.is_dir():
            if not recursive:
                raise ToolError(f"{path} is a folder: pass recursive=true to delete it and everything in it")
            shutil.rmtree(p)
        else:
            p.unlink()
    except OSError as exc:  # (what could be deleted before the error is gone)
        raise _cannot(context, path, "deleted", exc) from None
    return {"path": path}


def file_info(path: str, *, context: ToolContext) -> FileInfoResult:
    """Size in bytes, last-modified time (UTC, ISO 8601), whether it is a folder, and the MIME type
    (from the file name; ``inode/directory`` for folders)."""
    p = _existing_path(context, path)
    stat = p.stat()
    return {"path": path, "size": stat.st_size,
            "modified": datetime.fromtimestamp(stat.st_mtime, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "is_dir": p.is_dir(),
            "mime": "inode/directory" if p.is_dir() else mimetypes.guess_type(p.name)[0]
            or "application/octet-stream"}


async def _write_file(ctx: ToolContext, path: str, content: str) -> dict[str, Any]:
    p = _output_path(ctx, path, in_place=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return {"path": path, "bytes": len(content.encode())}


async def _list_files(ctx: ToolContext, path: str) -> dict[str, Any]:
    root = _readable(ctx, _existing_path(ctx, path or "."), path or ".")
    if not root.is_dir():
        raise ToolError(f"not a directory: {path}")
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames  # (os.walk leaves out one it cannot list)
                             if d not in _SKIP_DIRS and os.access(Path(dirpath, d), os.R_OK | os.X_OK))
        for name in sorted(n for n in filenames if os.access(Path(dirpath, n), os.R_OK)):
            files.append(str((Path(dirpath) / name).relative_to(ctx.workspace.resolve())))
            if len(files) >= 1000:
                return {"files": files, "truncated": True}
    return {"files": files, "truncated": False}


TOOLS: list[ToolSpec] = [
        *(tool_from_function(fn.__name__, fn)
          for fn in (read_file, edit_file, apply_patch, find_files, search_files, move_file, copy_file,
                     delete_file, file_info)),
        ToolSpec("write_file", "Create or overwrite a text file in the workspace.",
                 _schema(path=("string", "path relative to the workspace"),
                         content=("string", "full file contents")),
                 obj(path=STRING, bytes=INTEGER), _write_file),
        ToolSpec("list_files", "List files under a workspace directory (recursive). Files that cannot be "
                 "read and folders that cannot be listed or entered are left out.",
                 _schema(path=("string", "directory relative to the workspace; '.' for the root")),
                 obj(files=list_of(STRING), truncated=Type("boolean")), _list_files),
]
CODE: set[str] = set()
