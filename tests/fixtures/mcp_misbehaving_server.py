"""A real MCP server that misbehaves, for the tests: ``python mcp_misbehaving_server.py`` serves over
stdio a tool that dies mid-call and one that answers late."""

import asyncio
import os
import sys

from mcp.server import MCPServer

server = MCPServer("bad")


@server.tool()
def crash(name: str, padding: int = 0) -> str:
    """Write the environment variable ``name`` to stderr, then ``padding`` more characters, then exit
    (a server that dies mid-call)."""
    print(f"debug: {name}={os.environ.get(name, '')}" + "." * padding, file=sys.stderr, flush=True)
    os._exit(1)


@server.tool()
async def sleep(seconds: float) -> str:
    """Wait ``seconds`` before answering (a server that is slow or stuck)."""
    await asyncio.sleep(seconds)
    return "woke"


if __name__ == "__main__":
    server.run()
