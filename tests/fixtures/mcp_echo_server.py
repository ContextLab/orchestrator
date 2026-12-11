"""A real MCP server for the tests: ``python mcp_echo_server.py`` serves over stdio and
``python mcp_echo_server.py http PORT`` over streamable HTTP at ``http://127.0.0.1:PORT/mcp``."""

import os
import sys

from mcp.server import MCPServer

server = MCPServer("calc")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@server.tool(structured_output=False)
def greet(name: str, punctuation: str = "!") -> str:
    """Greet someone (a plain-text result, with an optional argument)."""
    return f"Hello, {name}{punctuation}"


@server.tool()
def getenv(name: str) -> str:
    """The value of an environment variable in the server's process ('' when unset)."""
    return os.environ.get(name, "")


if __name__ == "__main__":
    if sys.argv[1:2] == ["http"]:
        server.run("streamable-http", host="127.0.0.1", port=int(sys.argv[2]))
    else:
        server.run()
