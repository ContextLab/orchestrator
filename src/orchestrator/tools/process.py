"""Background process tools: start a command, read its output, write to it, stop it.

Processes live in the run's ``ToolContext.processes`` and are killed (whole process group) when the
run ends, however it ends. A background reader buffers their output, so reading never waits for one.
"""

from __future__ import annotations

import asyncio
import codecs
import os
import signal
from typing import Any, TypedDict

from .core import ToolContext, ToolError, ToolSpec, _kill_group, _process_env, tool_from_function

MAX_BUFFER_CHARS = 1_000_000  # unread output kept per process; older output is dropped
MAX_PROCESSES = 20
READ_WAIT_SECONDS = 0.5  # how long a read waits for output when none is buffered yet
WRITE_TIMEOUT_SECONDS = 10.0
STOP_GRACE_SECONDS = 3.0
READER_GRACE_SECONDS = 2.0  # how long stopping waits for the output pipe to close


class StartProcessResult(TypedDict):
    name: str
    pid: int


class ReadProcessResult(TypedDict):
    output: str
    running: bool
    exit_code: int | None
    more: bool


class WriteProcessResult(TypedDict):
    written: int


class StopProcessResult(TypedDict):
    exit_code: int


class BackgroundProcess:
    """A running shell command with its own process group and a background reader that buffers its
    output (stdout and stderr together). Quacks like ``asyncio.subprocess.Process`` for
    ``ToolContext.close``."""

    def __init__(self, proc: asyncio.subprocess.Process) -> None:
        self.proc = proc
        self.buffer = ""
        self.dropped = 0  # characters lost to the cap since the last read
        self.new_output = asyncio.Event()
        self._reader = asyncio.create_task(self._pump())

    @property
    def pid(self) -> int:
        return self.proc.pid

    @property
    def returncode(self) -> int | None:
        return self.proc.returncode

    def kill(self) -> None:
        self.proc.kill()

    async def wait(self) -> int:
        code = await self.proc.wait()
        await self._finish_reader()
        return code

    async def _finish_reader(self) -> None:
        """The reader ends once every process holding the pipe has closed it; a descendant that left
        the group (setsid, a daemon) can hold it forever, so wait briefly, then cancel the reader."""
        try:
            await asyncio.wait_for(self._reader, READER_GRACE_SECONDS)
        except (TimeoutError, asyncio.CancelledError):
            pass

    async def _pump(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        assert self.proc.stdout is not None
        while chunk := await self.proc.stdout.read(65536):
            self.buffer += decoder.decode(chunk)
            if len(self.buffer) > MAX_BUFFER_CHARS:
                self.dropped += len(self.buffer) - MAX_BUFFER_CHARS
                self.buffer = self.buffer[-MAX_BUFFER_CHARS:]
            self.new_output.set()
        self.new_output.set()

    async def take(self, max_chars: int) -> tuple[str, bool]:
        """Up to ``max_chars`` of the oldest unread output (waiting briefly if there is none yet) and
        whether more remains."""
        if not self.buffer and self.proc.returncode is None:
            self.new_output.clear()
            try:
                await asyncio.wait_for(self.new_output.wait(), READ_WAIT_SECONDS)
            except TimeoutError:
                pass
        note = f"[... {self.dropped} characters dropped: output was not read in time ...]\n" \
            if self.dropped else ""
        self.dropped = 0
        text, self.buffer = self.buffer[:max_chars], self.buffer[max_chars:]
        return note + text, bool(self.buffer)

    async def stop(self) -> int:
        """SIGTERM the group, then SIGKILL whatever is left after a short grace period."""
        try:
            os.killpg(self.pid, signal.SIGTERM)
        except OSError:
            pass
        try:
            await asyncio.wait_for(self.proc.wait(), STOP_GRACE_SECONDS)
        except TimeoutError:
            pass
        await _kill_group(self)  # also kills children that outlived the shell
        await self._finish_reader()
        return self.proc.returncode


def _process(context: ToolContext, name: str) -> BackgroundProcess:
    if name not in context.processes:
        known = ", ".join(sorted(context.processes)) or "none"
        raise ToolError(f"no process named '{name}' (running or exited: {known}): "
                        "start it with start_process")
    return context.processes[name]


async def start_process(command: str, name: str, *, context: ToolContext) -> StartProcessResult:
    """Start a shell command in the workspace in the background and give it a name; returns its pid.

    Read what it prints with read_process, send it input with write_process and stop it with
    stop_process. Its output (stdout and stderr together) is buffered while you do other things.
    Processes still running when the run ends are killed, together with their child processes."""
    name = name.strip()
    if not name:
        raise ToolError("name is empty: give the process a short name such as 'server'")
    if name in context.processes:
        state = "is still running" if context.processes[name].returncode is None else "has exited"
        raise ToolError(f"a process named '{name}' already exists and {state}: "
                        "stop_process it first or use another name")
    if sum(p.returncode is None for p in context.processes.values()) >= MAX_PROCESSES:
        raise ToolError(f"{MAX_PROCESSES} processes are already running: stop_process some first")
    try:
        proc = await asyncio.create_subprocess_exec(
            "/bin/sh", "-c", command, cwd=context.workspace, env=_process_env(),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT, start_new_session=True)
    except OSError as exc:
        raise ToolError(f"could not start the process ({exc}): check the command") from exc
    context.processes[name] = BackgroundProcess(proc)
    return {"name": name, "pid": proc.pid}


async def read_process(name: str, max_chars: int = 20_000, *,
                       context: ToolContext) -> ReadProcessResult:
    """Return the output a background process has printed since the last read, without waiting for it
    to finish, plus whether it is still running and its exit code (null while running).

    At most ``max_chars`` (default 20 000, at most 1 000 000) come back, oldest first; ``more`` says
    output is left for the next read. If the process printed more than 1 000 000 unread characters,
    the oldest were dropped and the output says how many."""
    if not 0 < max_chars <= MAX_BUFFER_CHARS:
        raise ToolError(f"max_chars {max_chars} is out of range: use 1 to {MAX_BUFFER_CHARS}")
    proc = _process(context, name)
    output, more = await proc.take(max_chars)
    return {"output": output, "running": proc.returncode is None, "exit_code": proc.returncode,
            "more": more}


async def write_process(name: str, text: str, *, context: ToolContext) -> WriteProcessResult:
    """Send text to a background process's standard input exactly as given (add "\\n" to end a line).
    Returns the number of characters written."""
    proc = _process(context, name)
    stdin = proc.proc.stdin
    if proc.returncode is not None or stdin is None or stdin.is_closing():
        raise ToolError(f"process '{name}' has exited (exit code {proc.returncode}): "
                        "read_process shows its last output")
    try:
        stdin.write(text.encode())
        await asyncio.wait_for(stdin.drain(), WRITE_TIMEOUT_SECONDS)
    except (BrokenPipeError, ConnectionResetError) as exc:
        raise ToolError(f"process '{name}' closed its input: read_process shows why it stopped") from exc
    except TimeoutError as exc:
        raise ToolError(f"process '{name}' is not reading its input: read_process shows what it is "
                        "doing, or stop_process it") from exc
    return {"written": len(text)}


async def stop_process(name: str, *, context: ToolContext) -> StopProcessResult:
    """Stop a background process and its child processes (SIGTERM, then SIGKILL after 3 seconds), forget
    it and return its exit code (negative: killed by that signal). Read its output first."""
    proc = _process(context, name)
    code = await proc.stop()
    del context.processes[name]
    return {"exit_code": code}


TOOLS: list[ToolSpec] = [
    tool_from_function(fn.__name__, fn) for fn in (start_process, read_process, write_process, stop_process)
]
# start_process runs a program; write_process feeds one (a shell or REPL runs what it is sent).
# read_process and stop_process only read output and signal.
CODE: set[str] = {"start_process", "write_process"}

__all__: list[Any] = ["TOOLS", "CODE", "BackgroundProcess"]
