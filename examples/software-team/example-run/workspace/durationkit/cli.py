"""Command-line logic for ``python -m durationkit <command> <duration>``."""

from __future__ import annotations

import sys

from durationkit.errors import DurationError
from durationkit.formatting import format_duration, format_number
from durationkit.normalize import normalize
from durationkit.parser import parse_duration

_COMMANDS = ("seconds", "normalize", "format")


def _error(message: str) -> int:
    sys.stderr.write(f"error: {message}\n")
    return 2


def _run(command: str, text: str) -> str:
    d = parse_duration(text)
    if command == "seconds":
        total = d.total_seconds()
        if float(total).is_integer():
            return str(int(total))
        return format_number(total)
    if command == "normalize":
        return format_duration(normalize(d))
    return format_duration(d)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI. Returns 0 on success and 2 on any error; never exits."""
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)
    if len(argv) != 2:
        return _error(
            "expected exactly two arguments: <command> <duration> "
            f"(got {len(argv)})"
        )
    command, text = argv
    if command not in _COMMANDS:
        return _error(
            f"unknown command '{command}' (expected one of: "
            + ", ".join(_COMMANDS)
            + ")"
        )
    try:
        result = _run(command, text)
    except DurationError as exc:
        return _error(str(exc))
    sys.stdout.write(result + "\n")
    return 0
