"""current_time and wait, run for real."""

import asyncio
import time
from datetime import datetime

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError


def call(name: str, ctx: ToolContext, **args):
    return asyncio.run(BUILTIN_TOOLS[name].fn(ctx, **args))


def err(name: str, ctx: ToolContext, **args) -> str:
    with pytest.raises(ToolError) as exc:
        call(name, ctx, **args)
    print(exc.value)
    return str(exc.value)


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(tmp_path)


def test_current_time_default_is_utc_and_now(ctx):
    before = int(time.time())
    out = call("current_time", ctx)
    print(out)
    assert out["timezone"] == "UTC"
    assert before <= out["unix"] <= int(time.time()) + 1
    assert datetime.fromisoformat(out["iso"]).utcoffset().total_seconds() == 0


def test_current_time_in_a_zone_matches_unix(ctx):
    out = call("current_time", ctx, timezone="Asia/Kolkata")
    print(out)
    parsed = datetime.fromisoformat(out["iso"])
    assert out["timezone"] == "Asia/Kolkata"
    assert parsed.utcoffset().total_seconds() == 5.5 * 3600
    assert int(parsed.timestamp()) == out["unix"]


def test_current_time_unknown_zone_names_an_example(ctx):
    for bad in ("Mars/Olympus", "", "../etc/passwd", "no such zone"):
        assert "America/New_York" in err("current_time", ctx, timezone=bad)


def test_wait_sleeps_and_reports(ctx):
    start = time.monotonic()
    out = call("wait", ctx, seconds=0.3)
    print(out)
    assert 0.3 <= time.monotonic() - start < 1.5
    assert 0.29 <= out["waited"] < 1.5


def test_wait_refuses_bad_values(ctx):
    for bad in (-1, float("nan"), float("inf"), 3600.5):
        msg = err("wait", ctx, seconds=bad)
        assert "3600" in msg


def test_wait_accepts_the_cap_but_is_cancellable(ctx):
    async def run():
        task = asyncio.create_task(BUILTIN_TOOLS["wait"].fn(ctx, seconds=3600))
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    start = time.monotonic()
    asyncio.run(run())
    assert time.monotonic() - start < 2


def test_neither_is_a_code_tool():
    assert not {"current_time", "wait"} & CODE_TOOLS
