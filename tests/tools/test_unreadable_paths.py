"""File-system errors a tool meets become one clear ToolError where every tool call is made (call_tool):
what the system said, the path in the workspace, and what to do. Real files, folders and links."""

import asyncio
import os

import pytest

from orchestrator import RunFailed, run
from orchestrator.tools import BUILTIN_TOOLS, ToolContext, ToolError, call_tool

pytestmark = pytest.mark.skipif(os.geteuid() == 0, reason="root reads and lists everything")


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "ws").mkdir()
    return ToolContext(tmp_path / "ws")


def call(ctx: ToolContext, name: str, **args):
    return asyncio.run(call_tool(BUILTIN_TOOLS[name], ctx, args))


def failure(ctx: ToolContext, name: str, **args) -> str:
    with pytest.raises(ToolError) as e:
        call(ctx, name, **args)
    print(f"{name}{args}: {e.value}")
    return str(e.value)


def test_a_file_that_cannot_be_read(ctx):
    (ctx.workspace / "notes").mkdir()
    secret = ctx.workspace / "notes" / "a.txt"
    secret.write_text("text")
    secret.chmod(0)
    try:
        for name, args in [("read_file", {"path": "notes/a.txt"}),
                           ("copy_file", {"src": "notes/a.txt", "dst": "b.txt"})]:
            message = failure(ctx, name, **args)
            assert message == ("Permission denied, notes/a.txt: check its permissions and those of the "
                               "folders above it, or use another path")
    finally:
        secret.chmod(0o644)


def test_a_folder_that_cannot_be_listed(ctx):
    locked = ctx.workspace / "locked"
    (locked / "inner").mkdir(parents=True)
    (locked / "inner" / "x.txt").write_text("x")
    locked.chmod(0)
    try:
        message = failure(ctx, "delete_file", path="locked", recursive=True)
    finally:
        locked.chmod(0o755)
    assert message.startswith("Permission denied, locked") and message.endswith(
        ": check its permissions and those of the folders above it, or use another path")
    assert (locked / "inner" / "x.txt").exists()


def test_a_loop_of_links(ctx):
    """loop -> loop: Python 3.11 and 3.12 raise RuntimeError when resolving it, later ones OSError
    (ELOOP) when opening it; both give the same error."""
    (ctx.workspace / "loop").symlink_to(ctx.workspace / "loop")
    message = failure(ctx, "write_file", path="loop", content="x")
    assert message == ("Too many levels of symbolic links, loop: a link on the path leads back to itself: "
                       "fix or remove the link")


def test_a_name_too_long(ctx):
    name = "n" * 300 + ".txt"
    message = failure(ctx, "write_file", path=name, content="x")
    assert message.startswith("File name too long") and message.endswith(": use a shorter name")
    assert str(ctx.workspace.parent) not in message


def test_a_tool_step_fails_with_the_same_error(tmp_path):
    """The runtime's tool steps go through call_tool too: the run fails with the ToolError's text."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "a.txt").write_text("text")
    (workspace / "a.txt").chmod(0)
    (tmp_path / "p.yaml").write_text(
        "name: unreadable\nsteps:\n  - id: read\n    tool: read_file\n    args: {path: a.txt}\n")
    try:
        with pytest.raises(RunFailed) as e:
            run(tmp_path / "p.yaml", workspace=workspace, runs_dir=tmp_path / "runs", echo=None)
    finally:
        (workspace / "a.txt").chmod(0o644)
    print(e.value)
    assert "Permission denied, a.txt: check its permissions" in str(e.value)
