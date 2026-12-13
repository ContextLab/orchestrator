"""scratchpad, memory and task_list: real folders, real file locks, real processes."""

import asyncio
import multiprocessing
from pathlib import Path

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError
from orchestrator.tools import memory as memory_module


def call(ctx: ToolContext, name: str, **args):
    return asyncio.run(BUILTIN_TOOLS[name].fn(ctx, **args))


def make_ctx(tmp_path: Path, workspace: str = "ws", **kw) -> ToolContext:
    (tmp_path / workspace).mkdir(exist_ok=True)
    return ToolContext(tmp_path / workspace, data_dir=tmp_path / "data", **kw)


def test_registered_and_not_code(tmp_path):
    for name in ("scratchpad", "memory", "task_list"):
        assert name in BUILTIN_TOOLS and name not in CODE_TOOLS
    schema = BUILTIN_TOOLS["scratchpad"].parameters
    assert schema["properties"]["path"]["type"] == ["string", "null"]
    assert "context" not in schema["properties"]


def test_run_scope_append_then_read(tmp_path):
    ctx = make_ctx(tmp_path)
    call(ctx, "scratchpad", action="append", text="one\n")
    call(ctx, "scratchpad", action="append", text="two\n")
    result = call(ctx, "scratchpad", action="read")
    assert result["text"] == "one\ntwo\n" and result["path"] == "notes.md"
    assert (ctx.workspace / ".scratch" / "run" / "notes.md").read_text() == "one\ntwo\n"


def test_write_list_delete(tmp_path):
    ctx = make_ctx(tmp_path)
    call(ctx, "scratchpad", action="write", path="sub/a.txt", text="x")
    call(ctx, "scratchpad", action="write", path="sub/a.txt", text="y")
    assert call(ctx, "scratchpad", action="read", path="sub/a.txt")["text"] == "y"
    assert call(ctx, "scratchpad", action="list")["files"] == ["sub/a.txt"]
    call(ctx, "scratchpad", action="delete", path="sub/a.txt")
    assert call(ctx, "scratchpad", action="list")["files"] == []
    with pytest.raises(ToolError, match="no such file"):
        call(ctx, "scratchpad", action="read", path="sub/a.txt")


def test_scopes_are_separate(tmp_path):
    ctx = make_ctx(tmp_path, pipeline_name="pipe", step_path="a/b[0]")
    call(ctx, "scratchpad", action="write", text="run text")
    for scope in ("pipeline", "step", "global"):
        with pytest.raises(ToolError, match="no such file"):
            call(ctx, "scratchpad", action="read", scope=scope)
    call(ctx, "scratchpad", action="write", scope="pipeline", text="pipe text")
    assert call(ctx, "scratchpad", action="read")["text"] == "run text"
    assert (tmp_path / "data/scratch/pipeline/pipe/notes.md").read_text() == "pipe text"


def test_step_scope_folder_is_sanitized(tmp_path):
    ctx = make_ctx(tmp_path, step_path="../../evil/loop[2]/s")
    call(ctx, "scratchpad", action="write", scope="step", text="t")
    folder = ctx.workspace / ".scratch" / "step"
    [created] = list(folder.iterdir())
    assert "/" not in created.name and "[" not in created.name and created.name != ".."
    assert (created / "notes.md").read_text() == "t"
    assert not (tmp_path / "evil").exists()


def test_pipeline_scope_needs_name(tmp_path):
    with pytest.raises(ToolError, match="pipeline name"):
        call(make_ctx(tmp_path), "scratchpad", action="read", scope="pipeline")


def test_pad_argument_only_matters_in_global_scope(tmp_path):
    ctx = make_ctx(tmp_path)
    call(ctx, "scratchpad", action="write", pad="other", text="r")
    assert call(ctx, "scratchpad", action="read")["text"] == "r"
    call(ctx, "scratchpad", action="write", scope="global", pad="p1", text="g1")
    with pytest.raises(ToolError, match="no such file"):
        call(ctx, "scratchpad", action="read", scope="global", pad="p2")
    with pytest.raises(ToolError, match="invalid pad name"):
        call(ctx, "scratchpad", action="read", scope="global", pad="../x")


def test_global_pad_shared_across_contexts(tmp_path):
    a, b = make_ctx(tmp_path, "ws1"), make_ctx(tmp_path, "ws2")
    call(a, "scratchpad", action="write", scope="global", pad="team", text="hello")
    assert call(b, "scratchpad", action="read", scope="global", pad="team")["text"] == "hello"


def _append_many(workspace: str, data_dir: str, tag: str) -> None:
    ctx = ToolContext(Path(workspace), data_dir=Path(data_dir))
    for i in range(200):
        asyncio.run(BUILTIN_TOOLS["scratchpad"].fn(
            ctx, action="append", scope="global", pad="busy", text=f"{tag} {i} " + "x" * 200 + "\n"))


def test_concurrent_appends_from_processes(tmp_path):
    ctx = make_ctx(tmp_path)
    mp = multiprocessing.get_context("spawn")
    procs = [mp.Process(target=_append_many, args=(str(ctx.workspace), str(ctx.data_dir), tag))
             for tag in ("A", "B")]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    lines = call(ctx, "scratchpad", action="read", scope="global", pad="busy")["text"].splitlines()
    assert len(lines) == 400
    assert all(line.endswith("x" * 200) and line[0] in "AB" for line in lines)


def test_lock_timeout_message(tmp_path, monkeypatch):
    import fcntl

    ctx = make_ctx(tmp_path)
    call(ctx, "scratchpad", action="write", scope="global", pad="held", text="x")
    monkeypatch.setattr(memory_module, "LOCK_TIMEOUT", 0.2)
    with open(tmp_path / "data/scratch/global/held/.lock", "a") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        with pytest.raises(ToolError) as err:
            call(ctx, "scratchpad", action="append", scope="global", pad="held", text="y")
        assert str(err.value) == "scratchpad 'held' is locked by another writer"
        with pytest.raises(ToolError) as err:
            call(ctx, "memory", action="set", key="k", value="v", scope="global", pad="held")
        assert str(err.value) == "scratchpad 'held' is locked by another writer"
        # reads do not take the lock
        assert call(ctx, "scratchpad", action="read", scope="global", pad="held")["text"] == "x"


def test_path_escape_refused(tmp_path):
    ctx = make_ctx(tmp_path)
    for action in ("read", "write", "append", "delete"):
        with pytest.raises(ToolError, match="outside the scratchpad"):
            call(ctx, "scratchpad", action=action, path="../x", text="t")
    with pytest.raises(ToolError, match="outside the scratchpad"):
        call(ctx, "scratchpad", action="write", path="/etc/x", text="t")


def test_pad_root_and_bookkeeping_paths_refused(tmp_path):
    ctx = make_ctx(tmp_path)
    call(ctx, "scratchpad", action="write", text="n")
    call(ctx, "memory", action="set", key="k", value="v")
    call(ctx, "task_list", action="add", task="t")
    lock = ctx.workspace / ".scratch/run/.lock"
    inode = lock.stat().st_ino
    for action in ("read", "write", "append", "delete"):
        for path in (".", "./", ".lock", "sub/..", ".notes.md.abc123.tmp"):
            with pytest.raises(ToolError, match="may use"):
                call(ctx, "scratchpad", action=action, path=path, text="t")
    assert lock.stat().st_ino == inode
    assert not list(ctx.workspace.glob(".scratch/.*.tmp"))
    assert call(ctx, "scratchpad", action="list")["files"] == ["notes.md"]


def test_run_pad_list_holds_only_the_pads_files(tmp_path):
    """python_env keeps its virtual environment under .scratch/venvs, outside every pad, and a second
    call with the same packages reuses it; memory and task_list keep their files in the pad: listing
    the run pad gives only the files written to it."""
    ctx = make_ctx(tmp_path)
    call(ctx, "scratchpad", action="write", text="n")
    call(ctx, "memory", action="set", key="k", value="v")
    call(ctx, "task_list", action="add", task="t")
    out = call(ctx, "python_env", code="print('ok')", packages=[])
    assert out["stdout"].strip() == "ok", out
    venvs = sorted((ctx.workspace / ".scratch" / "venvs").glob("venv-*"))
    assert len(venvs) == 1
    marker = (venvs[0] / ".ready").stat().st_mtime_ns
    again = call(ctx, "python_env", code="import sys; print(sys.prefix)", packages=[])
    assert again["stdout"].strip() == str(venvs[0]) and (venvs[0] / ".ready").stat().st_mtime_ns == marker
    files = call(ctx, "scratchpad", action="list")["files"]
    print(files[:5], len(files))
    assert files == ["notes.md"]


def test_lock_file_case_variants_refused(tmp_path):
    """A name that is ``.lock`` in any case is refused everywhere. ``MEMORY.JSON`` is refused where
    names differing only in case are one file (macOS, Windows); where they are different files
    (Linux) the pad may use it as its own. On both, the lock file and the memory stay as they were."""
    ctx = make_ctx(tmp_path)
    call(ctx, "scratchpad", action="write", text="n")
    call(ctx, "memory", action="set", key="k", value="v")
    pad = ctx.workspace / ".scratch/run"
    inode = (pad / ".lock").stat().st_ino
    same_file = (pad / "MEMORY.JSON").exists()  # the volume ignores case
    print("case-insensitive volume:", same_file)
    for path in (".LOCK", ".Lock", "MEMORY.JSON"):
        for action in ("write", "append", "read", "delete"):
            if same_file or path != "MEMORY.JSON":
                with pytest.raises(ToolError, match="may use"):
                    call(ctx, "scratchpad", action=action, path=path, text="t")
            else:
                call(ctx, "scratchpad", action=action, path=path, text="t")
    assert (pad / ".lock").stat().st_ino == inode
    assert call(ctx, "memory", action="get", key="k")["value"] == "v"
    assert not list(pad.glob(".*.tmp"))


def test_path_through_a_file_is_a_tool_error(tmp_path):
    ctx = make_ctx(tmp_path)
    call(ctx, "scratchpad", action="write", text="n")
    with pytest.raises(ToolError):
        call(ctx, "scratchpad", action="write", path="notes.md/x", text="t")


def test_symlinked_scratch_folder_refused(tmp_path):
    ctx = make_ctx(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (ctx.workspace / ".scratch").symlink_to(outside)
    for name, args in (("scratchpad", {"action": "write", "text": "t"}),
                       ("memory", {"action": "set", "key": "k", "value": "v"}),
                       ("task_list", {"action": "add", "task": "t"})):
        with pytest.raises(ToolError):
            call(ctx, name, **args)
    assert list(outside.iterdir()) == []


def test_symlinked_pad_refused(tmp_path):
    ctx = make_ctx(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    pads = tmp_path / "data/scratch/global"
    pads.mkdir(parents=True)
    (pads / "evil").symlink_to(outside)
    with pytest.raises(ToolError, match="symlink"):
        call(ctx, "scratchpad", action="write", scope="global", pad="evil", text="t")
    assert list(outside.iterdir()) == []


def test_symlink_planted_inside_pad_refused(tmp_path):
    ctx = make_ctx(tmp_path)
    call(ctx, "scratchpad", action="write", text="n")
    pad = ctx.workspace / ".scratch/run"
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    (pad / "notes.md").unlink()
    (pad / "notes.md").symlink_to(victim)
    (pad / "memory.json").symlink_to(victim)
    (pad / ".lock").unlink()
    (pad / ".lock").symlink_to(victim)
    for action in ("write", "append", "delete", "read"):
        with pytest.raises(ToolError, match="symlink"):
            call(ctx, "scratchpad", action=action, text="pwned")
    with pytest.raises(ToolError, match="symlink"):
        call(ctx, "memory", action="set", key="k", value="v")
    assert victim.read_text() == "precious"
    assert not list(pad.glob(".*.tmp"))


def test_bad_arguments(tmp_path):
    ctx = make_ctx(tmp_path)
    with pytest.raises(ToolError, match="unknown action"):
        call(ctx, "scratchpad", action="frobnicate")
    with pytest.raises(ToolError, match="unknown scope"):
        call(ctx, "scratchpad", action="list", scope="galaxy")
    with pytest.raises(ToolError, match="needs 'text'"):
        call(ctx, "scratchpad", action="write")


def test_memory_set_get_list(tmp_path):
    ctx = make_ctx(tmp_path)
    assert call(ctx, "memory", action="get", key="color")["value"] is None
    call(ctx, "memory", action="set", key="color", value="blue")
    call(ctx, "memory", action="set", key="size", value="L")
    assert call(ctx, "memory", action="get", key="color")["value"] == "blue"
    assert call(ctx, "memory", action="list")["keys"] == ["color", "size"]
    call(ctx, "memory", action="delete", key="color")
    assert call(ctx, "memory", action="list")["keys"] == ["size"]
    with pytest.raises(ToolError, match="no such key"):
        call(ctx, "memory", action="delete", key="color")
    call(ctx, "memory", action="set", key="g", value="1", scope="global", pad="mem")
    assert (tmp_path / "data/scratch/global/mem/memory.json").is_file()
    assert call(ctx, "memory", action="get", key="g")["value"] is None
    with pytest.raises(ToolError, match="needs 'key'"):
        call(ctx, "memory", action="get")


def test_task_list_add_update(tmp_path):
    ctx = make_ctx(tmp_path)
    assert call(ctx, "task_list", action="list") == {"tasks": []}
    call(ctx, "task_list", action="add", task="write code")
    result = call(ctx, "task_list", action="add", task="test it")
    assert result["tasks"] == [{"id": 1, "task": "write code", "status": "pending"},
                               {"id": 2, "task": "test it", "status": "pending"}]
    result = call(ctx, "task_list", action="update", task_id=1, status="done")
    assert result["tasks"][0]["status"] == "done"
    call(ctx, "task_list", action="delete", task_id=1)
    assert call(ctx, "task_list", action="add", task="ship")["tasks"][-1]["id"] == 3
    assert (ctx.workspace / ".scratch/run/tasks.json").is_file()
    with pytest.raises(ToolError, match="no task with id 9"):
        call(ctx, "task_list", action="update", task_id=9, status="done")
    with pytest.raises(ToolError, match="unknown status"):
        call(ctx, "task_list", action="update", task_id=2, status="finished")


def test_orchestrator_imports_without_fcntl_and_the_tools_say_why_they_cannot_lock(tmp_path):
    """Windows has no fcntl: a fresh Python in which importing fcntl fails (as there) still imports
    orchestrator, and a scratchpad write is a ToolError naming the problem."""
    import subprocess
    import sys

    script = ("import sys\n"
              "sys.modules['fcntl'] = None  # importing it now raises ImportError, as on Windows\n"
              "import asyncio, pathlib\n"
              "import orchestrator\n"
              "from orchestrator.tools import BUILTIN_TOOLS, ToolContext, ToolError\n"
              "ctx = ToolContext(pathlib.Path(sys.argv[1]))\n"
              "try:\n"
              "    asyncio.run(BUILTIN_TOOLS['scratchpad'].fn(ctx, action='write', text='x'))\n"
              "    print('WROTE')\n"
              "except ToolError as exc:\n"
              "    print('TOOLERROR', exc)\n")
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True,
                          timeout=60)
    print(done.stdout, done.stderr[-500:])
    assert done.stdout.startswith("TOOLERROR the scratchpad, memory and task_list tools need fcntl")
