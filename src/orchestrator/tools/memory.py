"""Memory and coordination tools: scratchpad, memory and task_list.

A scratchpad is a folder of files that lives for the step, the run, the pipeline or forever (global).
Writes hold an exclusive ``fcntl.flock`` on ``<pad>/.lock`` so parallel steps and separate runs can
share a pad without corrupting it. ``fcntl`` is POSIX only, so it is imported when a write needs
it: on Windows orchestrator still imports, and these tools say they need macOS or Linux.
"""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

from .core import ToolContext, ToolError, ToolSpec, tool_from_function
from .files import _cannot, _stat_or_none

LOCK_TIMEOUT = 30.0  # seconds to wait for another writer before giving up
LOCK_RETRY = 0.01
TEMP_NAME = re.compile(r"\..+\.tmp", re.IGNORECASE)  # see _replace_text
BOOKKEEPING = ("memory.json", "tasks.json")
SCOPES = ("step", "run", "pipeline", "global")
TASK_STATUSES = ("pending", "in_progress", "done")


class ScratchpadResult(TypedDict):
    scope: str
    pad: str
    path: str
    text: str | None
    files: list[str] | None


class MemoryResult(TypedDict):
    scope: str
    pad: str
    key: str | None
    value: str | None
    keys: list[str] | None


class Task(TypedDict):
    id: int
    task: str
    status: str


class TaskListResult(TypedDict):
    tasks: list[Task]


def _safe_name(name: str, what: str) -> str:
    """A single folder name: letters, digits, ``.``, ``_`` and ``-``, not starting with a dot."""
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", name):
        raise ToolError(f"invalid {what} '{name}': use letters, digits, '.', '_' and '-' "
                        "(not starting with '.')")
    return name


def _step_folder(step_path: str) -> str:
    """The step path as one folder name: ``/`` becomes ``.``, ``[`` becomes ``-``, ``]`` is dropped
    and any other unsafe character becomes ``_``, so ``a/b[0]`` is ``a.b-0`` and nothing can escape."""
    name = step_path.replace("/", ".").replace("[", "-").replace("]", "")
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return re.sub(r"^\.", "_", name) or "_"


def _pad_dir(scope: str, pad: str, ctx: ToolContext) -> Path:
    """The pad's folder; it may not be, or lie below, a symlink (and a workspace pad stays inside it)."""
    if scope in ("step", "run"):
        relative = ".scratch/step/" + _step_folder(ctx.step_path) if scope == "step" else ".scratch/run"
        ctx.path(relative)  # ToolError if a symlink leads out of the workspace
        return _without_symlinks(ctx.workspace, Path(relative))
    if scope == "pipeline":
        if not ctx.pipeline_name:
            raise ToolError("pipeline scope needs a pipeline name, and this run has none")
        return _without_symlinks(ctx.data_dir, Path("scratch/pipeline") / _step_folder(ctx.pipeline_name))
    if scope == "global":
        return _without_symlinks(ctx.data_dir, Path("scratch/global") / _safe_name(pad, "pad name"))
    raise ToolError(f"unknown scope '{scope}': use one of {', '.join(SCOPES)}")


def _without_symlinks(base: Path, relative: Path) -> Path:
    """``base / relative``, refusing it when any component of ``relative`` is a symlink."""
    current = base
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ToolError(f"'{relative}' contains a symlink, which the scratchpad refuses")
    return current


def _is_reserved(relative: Path) -> bool:
    """The pad's lock file and the temp files of atomic writes (top level of the pad)."""
    name = relative.name
    return len(relative.parts) == 1 and (name.casefold() == ".lock" or bool(TEMP_NAME.fullmatch(name)))


def _is_bookkeeping(relative: Path) -> bool:
    """Files other tools keep in the pad: not listed by scratchpad."""
    return _is_reserved(relative) or relative.as_posix() in BOOKKEEPING


def _confined(root: Path, relative: str) -> Path:
    """Resolve a path inside the pad; refuse paths that escape it or pass through a symlink."""
    lexical = Path(os.path.normpath(root / relative))
    if lexical != root and root not in lexical.parents:
        raise ToolError(f"path '{relative}' is outside the scratchpad")
    _without_symlinks(root, lexical.relative_to(root))
    candidate = lexical.resolve()
    if candidate != root.resolve() and root.resolve() not in candidate.parents:
        raise ToolError(f"path '{relative}' is outside the scratchpad")
    return candidate


def _inside(root: Path, relative: str) -> Path:
    """A file the agent may name: inside the pad, and neither the pad itself nor reserved."""
    candidate = _confined(root, relative)
    own = [root / name for name in (".lock", *BOOKKEEPING)]  # same file on case-insensitive volumes
    if (candidate == root.resolve() or _is_reserved(candidate.relative_to(root.resolve()))
            or any(f.exists() and candidate.exists() and os.path.samefile(candidate, f) for f in own)):
        raise ToolError(f"path '{relative}' is not a file the scratchpad tool may use")
    return candidate


@contextmanager
def _locked(root: Path, label: str) -> Iterator[None]:
    """Hold the pad's exclusive write lock; ToolError if another writer keeps it for 30 s."""
    try:
        import fcntl
    except ImportError:  # Windows has no fcntl
        raise ToolError("the scratchpad, memory and task_list tools need fcntl file locks, which this "
                        "system (Windows) does not have: run the pipeline on macOS or Linux, or in "
                        "WSL") from None
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + LOCK_TIMEOUT
    with open(_confined(root, ".lock"), "a") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise ToolError(f"scratchpad '{label}' is locked by another writer") from None
                time.sleep(LOCK_RETRY)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _replace_text(path: Path, text: str) -> None:
    """Write a file so that readers never see it half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(text)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _read_json(path: Path, default: object) -> object:
    return json.loads(path.read_text()) if path.is_file() else default


def scratchpad(action: str, scope: str = "run", pad: str = "shared", path: str | None = None,
               text: str | None = None, *, context: ToolContext) -> ScratchpadResult:
    """Read, append to, write, list or delete files in a scratchpad folder that outlives a single
    step. Scopes: step (this step only), run (the whole run), pipeline (every run of this pipeline)
    and global (shared by all pipelines; 'pad' names the pad, other scopes ignore it). 'path' is a
    file inside the pad and defaults to notes.md. Writes are locked, so parallel steps can share a pad."""
    root = _pad_dir(scope, pad, context)
    label = pad if scope == "global" else scope
    name = path or "notes.md"
    result: ScratchpadResult = {"scope": scope, "pad": pad, "path": name, "text": None, "files": None}
    if action == "list":
        result["files"] = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                                 if p.is_file() and not _is_bookkeeping(p.relative_to(root))
                                 ) if root.is_dir() else []
        return result
    doing = {"read": "read", "append": "written", "write": "written", "delete": "deleted"}.get(action, "used")
    try:
        target = _inside(root, name)
        if action == "read":
            _pad_file(target, name)
            result["text"] = target.read_text(errors="replace")
        elif action in ("append", "write"):
            if text is None:
                raise ToolError(f"'{action}' needs 'text'")
            with _locked(root, label):
                if action == "append":
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with open(target, "a") as handle:
                        handle.write(text)
                else:
                    _replace_text(target, text)
        elif action == "delete":
            with _locked(root, label):
                _pad_file(target, name)
                target.unlink()
        else:
            raise ToolError(f"unknown action '{action}': use read, append, write, list or delete")
    except OSError as err:
        raise _cannot(context, name, doing, err, root) from None
    return result


def _pad_file(target: Path, name: str) -> None:
    """A ToolError unless ``target`` is a file; OSError when that cannot be found out."""
    found = _stat_or_none(target)
    if found is None or not stat.S_ISREG(found.st_mode):
        raise ToolError(f"no such file in the scratchpad: {name}")


def memory(action: str, key: str | None = None, value: str | None = None, scope: str = "run",
           pad: str = "shared", *, context: ToolContext) -> MemoryResult:
    """Remember and recall string values by key, kept in memory.json in a scratchpad folder (same
    scopes and 'pad' as the scratchpad tool). Actions: get (value is null if the key is unset), set,
    delete and list (all keys). Pass structured values as JSON text."""
    root = _pad_dir(scope, pad, context)
    label = pad if scope == "global" else scope
    store = _confined(root, "memory.json")
    result: MemoryResult = {"scope": scope, "pad": pad, "key": key, "value": None, "keys": None}
    if action in ("get", "set", "delete") and key is None:
        raise ToolError(f"'{action}' needs 'key'")
    if action == "get":
        result["value"] = _read_json(store, {}).get(key)
    elif action == "list":
        result["keys"] = sorted(_read_json(store, {}))
    elif action in ("set", "delete"):
        if action == "set" and value is None:
            raise ToolError("'set' needs 'value'")
        with _locked(root, label):
            data = _read_json(store, {})
            if action == "set":
                data[key] = value
            elif data.pop(key, None) is None:
                raise ToolError(f"no such key: {key}")
            _replace_text(store, json.dumps(data, indent=2))
        result["value"] = value
    else:
        raise ToolError(f"unknown action '{action}': use get, set, delete or list")
    return result


def task_list(action: str, task: str | None = None, task_id: int | None = None,
              status: str | None = None, *, context: ToolContext) -> TaskListResult:
    """Keep a to-do list for this run. Actions: add (needs 'task'; status defaults to pending), update
    (needs 'task_id'; give a new 'status' of pending, in_progress or done and/or a new 'task' text),
    delete (needs 'task_id') and list. Always returns the full list."""
    root = _pad_dir("run", "", context)
    store = _confined(root, "tasks.json")
    if action == "list":
        return {"tasks": _read_json(store, [])}
    if action not in ("add", "update", "delete"):
        raise ToolError(f"unknown action '{action}': use add, update, delete or list")
    if status is not None and status not in TASK_STATUSES:
        raise ToolError(f"unknown status '{status}': use {', '.join(TASK_STATUSES)}")
    if action == "add" and not task:
        raise ToolError("'add' needs 'task'")
    if action != "add" and task_id is None:
        raise ToolError(f"'{action}' needs 'task_id'")
    with _locked(root, "run"):
        tasks: list[Task] = _read_json(store, [])
        if action == "add":
            tasks.append({"id": max((t["id"] for t in tasks), default=0) + 1, "task": task,
                          "status": status or "pending"})
        else:
            found = next((t for t in tasks if t["id"] == task_id), None)
            if found is None:
                raise ToolError(f"no task with id {task_id}")
            if action == "delete":
                tasks.remove(found)
            else:
                found["task"] = task or found["task"]
                found["status"] = status or found["status"]
        _replace_text(store, json.dumps(tasks, indent=2))
    return {"tasks": tasks}


TOOLS: list[ToolSpec] = [tool_from_function(fn.__name__, fn) for fn in (scratchpad, memory, task_list)]
CODE: set[str] = set()  # none of these run code
