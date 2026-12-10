"""``{{name}}`` placeholders in instructions.

A placeholder names one of the step's inputs, optionally followed by field names and list indexes:
``{{source.url}}``, ``{{items[0]}}``. Nothing else is allowed inside ``{{ }}`` — no expressions,
filters or defaults — and the validator rejects any placeholder that does not resolve. Single braces
are ordinary text, so prompts can contain JSON or code freely.
"""

from __future__ import annotations

import json
import re
from typing import Any

PATTERN = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)
_PATH = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)((?:\.[A-Za-z_][A-Za-z0-9_]*|\[\d+\])*)\s*\Z")
_SEGMENT = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)|\[(\d+)\]")


def find(text: str) -> list[str]:
    """The raw contents of every ``{{...}}`` in ``text``."""
    return [m.group(1) for m in PATTERN.finditer(text)]


def parse(content: str) -> tuple[str, list[str | int]]:
    """Split placeholder content into (input name, path). Raises ValueError if it is not a path."""
    match = _PATH.match(content)
    if not match:
        raise ValueError(f"'{{{{{content}}}}}' is not an input name or field path")
    path: list[str | int] = []
    for name, index in _SEGMENT.findall(match.group(2)):
        path.append(name if name else int(index))
    return match.group(1), path


def format_value(value: Any) -> str:
    """How a value appears in a prompt: strings as-is, everything else as JSON."""
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, ensure_ascii=False)


def render(text: str, values: dict[str, Any]) -> tuple[str, set[str]]:
    """Fill placeholders from ``values``; return the text and the set of input names used."""
    used: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        root, path = parse(match.group(1))
        used.add(root)
        value = values[root]
        for segment in path:
            try:
                value = None if value is None else value[segment]
            except (KeyError, IndexError, TypeError):
                raise ValueError(f"'{{{{{match.group(1).strip()}}}}}': the input has no "
                                 f"{segment!r} (value: {format_value(value)[:200]})") from None
        return format_value(value)

    return PATTERN.sub(replace, text), used
