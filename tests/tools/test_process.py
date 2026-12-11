"""Background process tools: real shell processes, real pipes, real process groups."""

import asyncio
import os
import shlex
import signal
import sys
import time

import pytest

from orchestrator import RunFailed, run
from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError
from orchestrator.tools.process import MAX_BUFFER_CHARS


def python_cmd(code: str) -> str:
    """A shell command line running ``code`` with this interpreter, unbuffered."""
    return f"{sys.executable} -u -c {shlex.quote(code)}"


ECHO_LOOP = python_cmd("import sys\nfor line in sys.stdin: print('echo:' + line.strip())")


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "ws").mkdir()
    return ToolContext(tmp_path / "ws")


async def call(ctx, tool, **args):
    return await BUILTIN_TOOLS[tool].fn(ctx, **args)


async def read_until(ctx, name, text, seconds=10.0):
    """Read a process repeatedly until ``text`` appears in what it printed."""
    seen = ""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        seen += (await call(ctx, "read_process", name=name))["output"]
        if text in seen:
            return seen
        await asyncio.sleep(0.05)
    raise AssertionError(f"{text!r} never appeared; saw {seen!r}")


async def wait_exit(ctx, name, seconds=10.0):
    deadline = time.monotonic() + seconds
    while ctx.processes[name].returncode is None and time.monotonic() < deadline:
        await asyncio.sleep(0.05)


def gone(pid: int, seconds: float = 5.0) -> bool:
    """True once no process has ``pid`` (a stopped process may linger briefly as a zombie)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_registered_and_code_membership():
    names = {"start_process", "read_process", "write_process", "stop_process"}
    assert names <= set(BUILTIN_TOOLS)
    assert {"start_process", "write_process"} <= CODE_TOOLS
    assert not {"read_process", "stop_process"} & CODE_TOOLS


def test_echo_roundtrip_then_stop_leaves_no_process(ctx):
    async def scenario():
        started = await call(ctx, "start_process", command=ECHO_LOOP, name="echo")
        assert started["name"] == "echo" and started["pid"] > 0
        written = await call(ctx, "write_process", name="echo", text="hello\n")
        assert written == {"written": 6}
        seen = await read_until(ctx, "echo", "echo:hello")
        info = await call(ctx, "read_process", name="echo")
        assert info["running"] is True and info["exit_code"] is None
        stopped = await call(ctx, "stop_process", name="echo")
        assert isinstance(stopped["exit_code"], int)
        return started["pid"], seen

    pid, seen = asyncio.run(scenario())
    print("saw:", repr(seen))
    assert gone(pid), "the stopped process must not be left running"
    assert ctx.processes == {}


def test_read_never_blocks_on_a_quiet_process(ctx):
    async def scenario():
        await call(ctx, "start_process", command="sleep 60", name="quiet")
        began = time.monotonic()
        result = await call(ctx, "read_process", name="quiet")
        elapsed = time.monotonic() - began
        await ctx.close()
        return result, elapsed

    result, elapsed = asyncio.run(scenario())
    assert result == {"output": "", "running": True, "exit_code": None, "more": False}
    assert elapsed < 2


def test_finished_process_reports_exit_code_and_both_streams(ctx):
    async def scenario():
        cmd = python_cmd("import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)")
        await call(ctx, "start_process", command=cmd, name="quick")
        seen = await read_until(ctx, "quick", "err")
        await wait_exit(ctx, "quick")
        info = await call(ctx, "read_process", name="quick")
        return seen, info

    seen, info = asyncio.run(scenario())
    assert "out" in seen and "err" in seen
    assert info["running"] is False and info["exit_code"] == 3


def test_stop_kills_children_of_the_shell(ctx):
    async def scenario():
        await call(ctx, "start_process", command="sleep 300 & echo child=$!; wait", name="tree")
        seen = await read_until(ctx, "tree", "child=")
        child = int(seen.split("child=")[1].split()[0])
        os.kill(child, 0)  # alive
        await call(ctx, "stop_process", name="tree")
        return child

    assert gone(asyncio.run(scenario())), "the shell's child must be killed with it"


def test_buffer_is_capped_and_read_in_pieces(ctx):
    async def scenario():
        total = MAX_BUFFER_CHARS * 2 + 5000
        cmd = python_cmd(f"import sys; sys.stdout.write('x' * {total})")
        await call(ctx, "start_process", command=cmd, name="big")
        await wait_exit(ctx, "big")
        await asyncio.sleep(0.5)  # let the reader drain the pipe
        first = await call(ctx, "read_process", name="big", max_chars=1000)
        rest = await call(ctx, "read_process", name="big", max_chars=MAX_BUFFER_CHARS)
        again = await call(ctx, "read_process", name="big")
        return first, rest, again

    first, rest, again = asyncio.run(scenario())
    assert first["more"] is True and "characters dropped" in first["output"]
    assert len(first["output"]) < 1200
    assert rest["more"] is False and MAX_BUFFER_CHARS - 1500 < len(rest["output"]) <= MAX_BUFFER_CHARS
    assert again["output"] == ""


def test_errors_say_how_to_fix(ctx):
    async def scenario():
        with pytest.raises(ToolError, match="no process named 'nope'.*start_process"):
            await call(ctx, "read_process", name="nope")
        with pytest.raises(ToolError, match="no process named 'nope'"):
            await call(ctx, "stop_process", name="nope")
        with pytest.raises(ToolError, match="name"):
            await call(ctx, "start_process", command="true", name="  ")
        await call(ctx, "start_process", command="sleep 60", name="a")
        with pytest.raises(ToolError, match="already.*stop_process"):
            await call(ctx, "start_process", command="sleep 60", name="a")
        await call(ctx, "stop_process", name="a")
        await call(ctx, "start_process", command="exit 0", name="done")
        await wait_exit(ctx, "done")
        with pytest.raises(ToolError, match="has exited.*read_process"):
            await call(ctx, "write_process", name="done", text="x")
        await ctx.close()

    asyncio.run(scenario())


def test_close_kills_everything_still_running(ctx):
    async def scenario():
        pids = []
        for name in ("one", "two"):
            pids.append((await call(ctx, "start_process", command="sleep 300", name=name))["pid"])
        await ctx.close()
        return pids

    pids = asyncio.run(scenario())
    assert all(gone(p) for p in pids)
    assert ctx.processes == {}


def test_close_kills_children_left_after_the_shell_exited(ctx):
    async def scenario():
        await call(ctx, "start_process", command="sleep 300 & echo child=$!", name="orphaner")
        seen = await read_until(ctx, "orphaner", "child=")
        child = int(seen.split("child=")[1].split()[0])
        await wait_exit(ctx, "orphaner")
        assert ctx.processes["orphaner"].returncode == 0, "the shell has exited; its child has not"
        os.kill(child, 0)
        await ctx.close()
        return child

    assert gone(asyncio.run(scenario())), "close must kill the group's leftover child"


def test_stop_returns_even_if_a_descendant_that_left_the_group_holds_the_output(ctx):
    spawn = python_cmd("import subprocess; p = subprocess.Popen(['sleep', '300'], start_new_session=True); "
                       "print('holder=%d' % p.pid, flush=True)")

    async def scenario():
        await call(ctx, "start_process", command=f"{spawn}; sleep 300", name="held")
        seen = await read_until(ctx, "held", "holder=")
        holder = int(seen.split("holder=")[1].split()[0])
        began = time.monotonic()
        try:
            await call(ctx, "stop_process", name="held")
            return holder, time.monotonic() - began
        finally:
            os.kill(holder, signal.SIGKILL)  # outside the group: the tool cannot reach it

    holder, elapsed = asyncio.run(scenario())
    print(f"stop_process took {elapsed:.1f}s")
    assert elapsed < 10
    assert gone(holder)


def test_close_returns_even_if_a_descendant_that_left_the_group_holds_the_output(ctx):
    spawn = python_cmd("import subprocess; p = subprocess.Popen(['sleep', '300'], start_new_session=True); "
                       "print('holder=%d' % p.pid, flush=True)")

    async def scenario():
        await call(ctx, "start_process", command=f"{spawn}; sleep 300", name="held")
        seen = await read_until(ctx, "held", "holder=")
        holder = int(seen.split("holder=")[1].split()[0])
        began = time.monotonic()
        try:
            await ctx.close()
            return time.monotonic() - began
        finally:
            os.kill(holder, signal.SIGKILL)

    assert asyncio.run(scenario()) < 10


PIPELINE = """
    name: bg
    steps:
      - id: start
        tool: start_process
        args: {{command: "{command}", name: sleeper}}
      - id: written
        tool: shell
        args: {{command: "until [ -s pid.txt ]; do sleep 0.1; done"}}
      - id: next
        tool: read_file
        args: {{path: {path}}}
    outputs:
      pid: $start.pid
"""
# the process itself, and a child that outlives its shell
COMMANDS = ["echo $$ > pid.txt; exec sleep 300", "sleep 300 & echo $! > pid.txt"]


@pytest.mark.parametrize("command", COMMANDS)
def test_run_end_kills_process_on_success(write_pipeline, tmp_path, command):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "there.txt").write_text("hi")
    p = write_pipeline(PIPELINE.format(command=command, path="there.txt"))
    run(p, runs_dir=tmp_path / "runs", workspace=ws, echo=None)
    assert gone(int((ws / "pid.txt").read_text())), "a finished run must not leave its process running"


@pytest.mark.parametrize("command", COMMANDS)
def test_run_end_kills_process_when_the_run_fails(write_pipeline, tmp_path, command):
    ws = tmp_path / "ws"
    ws.mkdir()
    p = write_pipeline(PIPELINE.format(command=command, path="missing.txt"))
    with pytest.raises(RunFailed):
        run(p, runs_dir=tmp_path / "runs", workspace=ws, echo=None)
    assert gone(int((ws / "pid.txt").read_text())), "a failed run must not leave its process running"
