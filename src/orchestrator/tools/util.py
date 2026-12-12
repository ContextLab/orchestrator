"""Small utilities: the current time in a time zone, and a pause. Neither runs code."""

from __future__ import annotations

import asyncio
import math
import time
from datetime import datetime
from typing import TypedDict
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .core import ToolError, ToolSpec, tool_from_function

CODE: set[str] = set()
MAX_WAIT_SECONDS = 3600.0


class CurrentTimeResult(TypedDict):
    iso: str
    timezone: str
    unix: int


async def current_time(timezone: str = "UTC") -> CurrentTimeResult:
    """The current date and time in an IANA time zone (default UTC): ``{iso, timezone, unix}``, where
    ``iso`` is ISO 8601 with the zone's offset and ``unix`` is whole seconds since 1970."""
    try:
        zone = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        raise ToolError(f"unknown time zone '{timezone}': use an IANA name such as 'America/New_York', "
                        "'Europe/London' or 'UTC' (a computer without time zone data needs "
                        "`pip install tzdata`)") from None
    now = datetime.now(zone)
    return {"iso": now.isoformat(timespec="seconds"), "timezone": timezone, "unix": int(now.timestamp())}


class WaitResult(TypedDict):
    waited: float


async def wait(seconds: float) -> WaitResult:
    """Pause for ``seconds`` (0 to 3600), then return ``{waited}``, the seconds actually waited.
    Cancelling the run stops the pause at once."""
    if (not isinstance(seconds, int | float) or isinstance(seconds, bool) or not math.isfinite(seconds)
            or not 0 <= seconds <= MAX_WAIT_SECONDS):
        raise ToolError(f"seconds must be a number from 0 to {MAX_WAIT_SECONDS:g}: use a value in "
                        "range (for a longer pause, wait again)")
    start = time.monotonic()
    await asyncio.sleep(seconds)
    return {"waited": round(time.monotonic() - start, 3)}


TOOLS: list[ToolSpec] = [tool_from_function(fn.__name__, fn) for fn in (current_time, wait)]
