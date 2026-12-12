"""MCP servers' tools, used like built-in tools (through the official ``mcp`` SDK, extra ``mcp``).

A pipeline lists servers under ``mcp:``; each server's tools are named ``<server>.<tool>``. A server
is started (or connected to) for the run's steps and closed when the run ends, however it ends;
validating the pipeline first starts it once more, briefly, to list its tools.

The SDK runs each connection inside anyio task groups, which must be entered and left by one task, and
which would wrap any exception raised inside them in an ``ExceptionGroup``. So each server is owned by
its own background task that opens the connection, waits to be told to stop, and closes it; the steps
call tools through the open session from their own tasks.
"""

from __future__ import annotations

import asyncio
import os
import re
import string
import tempfile
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import ModuleType
from typing import Any

from ._lazy import lazy_import
from .runlog import redact, register_secret, secrets_in_environment
from .spec import McpServer
from .tools.core import ToolContext, ToolError, ToolSpec, _process_env
from .types import ANY

START_TIMEOUT = 20.0  # seconds for a server to start and list its tools
STDERR_TAIL = 2000  # characters of a failed server's stderr shown in the error
NOT_SECRET = frozenset({"HOME", "PATH", "PWD", "OLDPWD", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL",
                        "LC_CTYPE", "TMPDIR", "TEMP", "TMP", "TERM", "HOSTNAME", "XDG_CONFIG_HOME",
                        "XDG_CACHE_HOME", "XDG_DATA_HOME", "VIRTUAL_ENV", "CONDA_PREFIX"})
# ordinary variables an env: value may use: not hidden, or every home path would be [redacted:HOME]
_REQUEST_TIMEOUT = -32001  # the JSON-RPC error code the SDK raises when a request times out


def _mcp(module: str = "mcp") -> ModuleType:
    """A module of the ``mcp`` SDK, installed on demand (the ``mcp`` extra)."""
    return lazy_import(module, "mcp", "MCP servers")


def _describe(exc: BaseException) -> str:
    """The messages of an exception, or of every exception inside an exception group."""
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(_describe(e) for e in exc.exceptions)
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def _env(name: str, server: McpServer) -> dict[str, str]:
    """The server's environment over the SDK's safe defaults: PATH with this Python first (as for the
    shell tools, so ``python`` is this environment's), then ``env:`` with ``$NAME`` taken from the
    environment. Values are never logged; each variable a value takes from the environment (other
    than the ordinary ones in NOT_SECRET) is registered as a secret, so the run record, tool errors
    and the console hide its value as [redacted:VARIABLE]; values under 8 characters are never
    hidden. Errors name only the variable."""
    env = {"PATH": _process_env()["PATH"]}
    for key, value in server.env.items():
        try:
            template = string.Template(value)
            env[key] = template.substitute(os.environ)
            for source in set(template.get_identifiers()) - NOT_SECRET:
                register_secret(source, os.environ[source])
        except KeyError as exc:
            raise ToolError(f"MCP server '{name}': env {key} uses ${exc.args[0]}, which is not set") from None
        except ValueError:
            raise ToolError(f"MCP server '{name}': env {key} has a '$' that is not $NAME or ${{NAME}} "
                            "(write $$ for a literal $)") from None
    return env


class _Server:
    """One server's connection, owned by a background task (see the module docstring)."""

    def __init__(self, name: str, server: McpServer, cwd: Path):
        self.name = name
        self.server = server
        self.cwd = cwd
        self.stderr = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        self.stop = asyncio.Event()
        self.ready: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self.task: asyncio.Task[None] | None = None

    def stderr_tail(self) -> str:
        self.stderr.seek(0)
        # redacted before it is cut, so a secret split by the cut is still found whole
        tail = redact(self.stderr.read(), secrets_in_environment())[-STDERR_TAIL:].strip()
        if not tail:
            return ""
        return "\n  server stderr (last lines):\n" + "\n".join(f"    {line}" for line in tail.splitlines())

    def _transport(self) -> Any:
        mcp = _mcp()
        if self.server.command is not None:
            command, *args = self.server.command
            params = mcp.StdioServerParameters(command=command, args=args, env=_env(self.name, self.server),
                                               cwd=self.cwd)
            return mcp.stdio_client(params, errlog=self.stderr)
        http = _mcp("mcp.client.streamable_http")
        return http.streamable_http_client(self.server.url)

    async def _own(self) -> None:
        try:
            mcp = _mcp()
            async with self._transport() as streams, mcp.ClientSession(*streams) as session:
                await session.initialize()
                self.ready.set_result(session)
                await self.stop.wait()
        except asyncio.CancelledError:
            self.ready.cancel()  # no effect once started
            raise
        except Exception as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
            # after a successful start, a lost connection shows in the tool calls that then fail

    async def start(self) -> Any:
        """Start the owner task and return the open session (ToolError when the server fails)."""
        self.task = asyncio.create_task(self._own())
        try:
            return await asyncio.shield(self.ready)  # a timeout must not cancel the shared future
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"MCP server '{self.name}' did not start: {_describe(exc)}"
                            f"{self.stderr_tail()}") from exc

    async def close(self) -> None:
        if self.task is not None:
            if self.ready.done() and not self.ready.cancelled() and self.ready.exception() is None:
                self.stop.set()
            else:
                self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
        self.stderr.close()

    async def tools(self, session: Any) -> dict[str, ToolSpec]:
        """Every tool the server lists, as ``<server>.<tool>`` (following pagination)."""
        types = _mcp("mcp.types")
        listed, cursor = [], None
        while True:
            page = await session.list_tools(
                params=types.PaginatedRequestParams(cursor=cursor) if cursor else None)
            listed.extend(page.tools)
            cursor = page.next_cursor
            if not cursor:
                break
        return {f"{self.name}.{tool.name}": self._spec(session, tool) for tool in listed}

    def _spec(self, session: Any, tool: Any) -> ToolSpec:
        full = f"{self.name}.{tool.name}"
        schema = dict(tool.input_schema or {})
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})

        async def call(ctx: ToolContext, **args: Any) -> Any:
            try:
                result = await session.call_tool(tool.name, args, read_timeout_seconds=ctx.shell_timeout)
            except Exception as exc:  # the connection failed (e.g. the server exited), or timed out
                if getattr(exc, "code", None) == _REQUEST_TIMEOUT:
                    raise ToolError(f"{full} did not answer within {ctx.shell_timeout:g} s (the fixed "
                                    "limit for one call): ask it for less, or check that the server "
                                    "is not stuck") from None
                raise ToolError(f"MCP server '{self.name}' failed during {full}: {_describe(exc)}"
                                f"{self.stderr_tail()}") from exc
            text = "\n".join(part.text if part.type == "text" else f"[{part.type} content not shown]"
                             for part in result.content)
            if result.is_error:
                raise ToolError(text or f"{full} failed (the server gave no message)")
            if result.structured_content is not None:
                return result.structured_content
            return text

        # models may call tools only by names made of letters, digits, '_' and '-'
        wire = re.sub(r"[^A-Za-z0-9_-]", "_", f"{self.name}__{tool.name}")[:64]
        return ToolSpec(wire, tool.description or tool.title or f"{full} (MCP tool)", schema, ANY, call,
                        strict=False)


@asynccontextmanager
async def open_mcp_tools(servers: dict[str, McpServer], cwd: Path) -> AsyncIterator[dict[str, ToolSpec]]:
    """Start (or connect to) every server and yield their tools by ``<server>.<tool>`` name; close
    every server on exit. Commands run in ``cwd``. A server that fails to start, or does not list its
    tools within START_TIMEOUT seconds, raises ToolError (with the end of its stderr)."""
    opened: list[_Server] = []
    try:
        tools: dict[str, ToolSpec] = {}
        for name, server in servers.items():
            owner = _Server(name, server, cwd)
            opened.append(owner)
            try:
                async with asyncio.timeout(START_TIMEOUT):
                    tools.update(await owner.tools(await owner.start()))
            except TimeoutError:
                raise ToolError(f"MCP server '{name}' did not start and list its tools within "
                                f"{START_TIMEOUT:.0f} s{owner.stderr_tail()}") from None
        yield tools
    finally:
        for owner in reversed(opened):
            await owner.close()


def list_mcp_tools(name: str, server: McpServer, cwd: Path) -> dict[str, ToolSpec]:
    """One server's tools, found by starting it and closing it again (for validation). Runs in its own
    thread and event loop, so it works whether or not the caller is inside one. The specs are for
    their names and schemas: their server is closed, so calling them fails."""

    async def listing() -> dict[str, ToolSpec]:
        async with open_mcp_tools({name: server}, cwd) as tools:
            return tools

    with ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, listing()).result()
