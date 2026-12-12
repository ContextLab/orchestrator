"""serial_port, bluetooth and lsl, run for real: an os.openpty() pair stands in for a serial device, a
real LSL outlet (and a real inlet) in this process stands in for an LSL instrument, and the Bluetooth
scan asks the real radio (skipped, with the reason, when the computer has none or the terminal may not
use it). Nothing here writes to a real serial or Bluetooth device."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError

serial = pytest.importorskip("serial", reason="pyserial is not installed (extra 'devices')")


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


@pytest.fixture
def pty_pair():
    """(master fd, slave fd, slave path): the master plays the device, the tool opens the slave path."""
    master, slave = os.openpty()
    path = os.ttyname(slave)
    print("pty slave:", path)
    yield master, slave, path
    os.close(master)
    os.close(slave)


def read_master(master: int, want: int, wait: float = 5.0) -> bytes:
    got = b""
    end = time.monotonic() + wait
    while len(got) < want and time.monotonic() < end:
        try:
            got += os.read(master, 1024)
        except BlockingIOError:
            time.sleep(0.02)
    return got


def test_registered_and_not_code_tools():
    for name in ("serial_port", "bluetooth", "lsl"):
        assert name in BUILTIN_TOOLS
        assert name not in CODE_TOOLS


# ---------------------------------------------------------------------------- serial_port
def test_serial_list_returns_ports(ctx):
    out = call("serial_port", ctx, action="list")
    print(out)
    assert isinstance(out["ports"], list)
    assert all({"device", "description"} <= set(p) for p in out["ports"])


def test_serial_write_text_reaches_the_other_end(ctx, pty_pair):
    master, _slave, path = pty_pair
    out = call("serial_port", ctx, action="write", port=path, data="hello\n")
    print(out)
    assert out["written"] == 6
    assert read_master(master, 6) == b"hello\n"


def test_serial_write_hex_sends_raw_bytes(ctx, pty_pair):
    master, _slave, path = pty_pair
    out = call("serial_port", ctx, action="write", port=path, data="hex:00 ff 7e")
    assert out["written"] == 3
    assert read_master(master, 3) == b"\x00\xff\x7e"


def test_serial_write_text_prefix_sends_a_literal_hex_prefix(ctx, pty_pair):
    master, _slave, path = pty_pair
    call("serial_port", ctx, action="write", port=path, data="text:hex:41")
    assert read_master(master, 6) == b"hex:41"


def test_serial_read_text(ctx, pty_pair):
    master, _slave, path = pty_pair
    threading.Timer(0.3, os.write, (master, "température 21\n".encode())).start()
    out = call("serial_port", ctx, action="read", port=path, timeout=5)
    print(out)
    assert out["data"] == "température 21\n"
    assert out["encoding"] == "text"
    assert out["bytes"] == len("température 21\n".encode())


def test_serial_read_binary_comes_back_as_hex(ctx, pty_pair):
    master, _slave, path = pty_pair
    threading.Timer(0.3, os.write, (master, b"\x00\xff\xfe\x01")).start()
    out = call("serial_port", ctx, action="read", port=path, timeout=5)
    print(out)
    assert out == {"data": "00fffe01", "encoding": "hex", "bytes": 4}


def test_serial_read_with_nothing_sent_times_out_empty(ctx, pty_pair):
    _master, _slave, path = pty_pair
    start = time.monotonic()
    out = call("serial_port", ctx, action="read", port=path, timeout=0.5)
    assert out == {"data": "", "encoding": "text", "bytes": 0}
    assert time.monotonic() - start < 3


def test_serial_refuses_regular_files_and_directories(ctx, tmp_path):
    f = tmp_path / "plain.txt"
    f.write_text("keep me")
    assert "not a serial device" in err("serial_port", ctx, action="write", port=str(f), data="x")
    assert f.read_text() == "keep me"
    assert "not a serial device" in err("serial_port", ctx, action="read", port=str(tmp_path))
    # a name that looks like a device but is a regular file in the workspace
    fake = tmp_path / "ttyUSB0"
    fake.write_text("keep me")
    assert "not a serial device" in err("serial_port", ctx, action="write", port=str(fake), data="x")
    assert "not a serial device" in err("serial_port", ctx, action="write", port="/dev/null", data="x")
    assert "not a serial device" in err("serial_port", ctx, action="write", port="relative/tty", data="x")
    assert fake.read_text() == "keep me"


def test_serial_validates_arguments(ctx, pty_pair):
    _m, _s, path = pty_pair
    assert "port" in err("serial_port", ctx, action="write", data="x")
    assert "data" in err("serial_port", ctx, action="write", port=path)
    assert "no data" in err("serial_port", ctx, action="read", port=path, data="x")
    assert "action" in err("serial_port", ctx, action="open", port=path)
    assert "baudrate" in err("serial_port", ctx, action="read", port=path, baudrate=0)
    assert "timeout" in err("serial_port", ctx, action="read", port=path, timeout=3600)
    assert "hex" in err("serial_port", ctx, action="write", port=path, data="hex:zz")
    assert "too long" in err("serial_port", ctx, action="write", port=path, data="x" * 100_000)


def test_serial_missing_device_says_how_to_fix(ctx):
    msg = err("serial_port", ctx, action="read", port="/dev/ttyUSB-no-such-device")
    assert "list" in msg


# ---------------------------------------------------------------------------- bluetooth
def test_bluetooth_validates_before_touching_the_radio(ctx):
    assert "address" in err("bluetooth", ctx, action="read", characteristic="2a00")
    assert "MAC" in err("bluetooth", ctx, action="read", address="not-an-address", characteristic="2a00")
    mac = "AA:BB:CC:DD:EE:FF"
    assert "characteristic" in err("bluetooth", ctx, action="read", address=mac)
    assert "UUID" in err("bluetooth", ctx, action="read", address=mac, characteristic="nope")
    assert "data" in err("bluetooth", ctx, action="write", address=mac, characteristic="2a00")
    assert "seconds" in err("bluetooth", ctx, action="scan", seconds=9999)
    assert "action" in err("bluetooth", ctx, action="pair")
    assert "hex" in err("bluetooth", ctx, action="write", address=mac, characteristic="2a00", data="hex:q")


_SCAN = """
import asyncio, json, sys
from orchestrator.tools import BUILTIN_TOOLS, ToolContext, ToolError
try:
    out = asyncio.run(BUILTIN_TOOLS["bluetooth"].fn(ToolContext(__import__("pathlib").Path(".")),
                                                    action="scan", seconds=2))
    print("RESULT", json.dumps(out))
except ToolError as exc:
    print("TOOLERROR", exc)
"""


def test_bluetooth_scan_returns_a_list():
    """Run in a child process with a hard timeout: macOS asks (or aborts the process) when the terminal
    app has no Bluetooth permission, and neither may hang or kill the test run."""
    pytest.importorskip("bleak", reason="bleak is not installed (extra 'devices')")
    try:
        done = subprocess.run([sys.executable, "-c", _SCAN], capture_output=True, text=True, timeout=45)
    except subprocess.TimeoutExpired:
        pytest.skip("Bluetooth scan did not finish in 45 s (a permission dialog may be waiting)")
    print(done.stdout, done.stderr)
    if done.returncode != 0:
        pytest.skip(f"Bluetooth scan ended with status {done.returncode} (no permission for this "
                    f"terminal app?): {done.stderr.strip()[-200:]}")
    line = next(ln for ln in done.stdout.splitlines() if ln.startswith(("RESULT", "TOOLERROR")))
    if line.startswith("TOOLERROR"):
        message = line[len("TOOLERROR "):]
        if any(w in message.lower() for w in ("adapter", "permission", "authoriz", "powered", "turned off")):
            pytest.skip(message)
        pytest.fail(message)
    out = json.loads(line[len("RESULT "):])
    print(out)
    assert isinstance(out["devices"], list)
    for device in out["devices"]:
        assert {"address", "name", "rssi"} <= set(device)


# ---------------------------------------------------------------------------- lsl
@pytest.fixture
def pylsl():
    mod = pytest.importorskip("pylsl", reason="pylsl or liblsl is not installed (extra 'devices')")
    return mod


def test_lsl_finds_pulls_and_pushes(ctx, pylsl):
    info = pylsl.StreamInfo("orc-test", "EEG", 2, 0, pylsl.cf_float32, "orc-test-source")
    holder = [pylsl.StreamOutlet(info)]  # a list: the outlet is deleted at the end, after the thread
    sent = [[float(i), i + 0.5] for i in range(10)]

    def feed():
        holder[0].wait_for_consumers(15)  # the tool's inlet; samples pushed earlier would be lost
        for row in sent:
            holder[0].push_sample(row)
            time.sleep(0.02)

    thread = threading.Thread(target=feed)
    thread.start()
    try:
        found = call("lsl", ctx, action="find", stream="orc-test", seconds=5)
        print(found)
        assert [(s["name"], s["type"], s["channels"], s["source_id"]) for s in found["streams"]] == [
            ("orc-test", "EEG", 2, "orc-test-source")]
        other = call("lsl", ctx, action="find", stream="orc-test", type="Markers", seconds=0.5)
        assert other["streams"] == []
        pulled = call("lsl", ctx, action="pull", stream="orc-test", seconds=3)
        print(pulled)
    finally:
        thread.join()
        holder.clear()
    assert pulled["samples"] == sent
    assert pulled["channels"] == 2
    assert len(pulled["timestamps"]) == 10
    assert pulled["timestamps"] == sorted(pulled["timestamps"])
    assert pulled["truncated"] is False


def test_lsl_push_reaches_an_inlet(ctx, pylsl):
    got: list = []

    def listen():
        for _ in range(60):
            found = pylsl.resolve_byprop("name", "orc-push", timeout=0.25)
            if found:
                inlet = pylsl.StreamInlet(found[0])
                inlet.open_stream(10)
                end = time.monotonic() + 8
                while len(got) < 3 and time.monotonic() < end:
                    chunk, _stamps = inlet.pull_chunk(timeout=0.2)
                    got.extend(chunk)
                return

    thread = threading.Thread(target=listen)
    thread.start()
    out = call("lsl", ctx, action="push", stream="orc-push", type="Test",
               samples=[[1.0, 2.0], [3.5, 4.5], [5.0, 6.0]], seconds=10)
    thread.join()
    print(out, got)
    assert out["pushed"] == 3
    assert got == [[1.0, 2.0], [3.5, 4.5], [5.0, 6.0]]


def test_lsl_push_without_a_listener_says_so(ctx, pylsl):
    msg = err("lsl", ctx, action="push", stream="orc-nobody", samples=[[1.0]], seconds=0.5)
    assert "no inlet" in msg


def test_lsl_pull_of_a_missing_stream_says_so(ctx, pylsl):
    msg = err("lsl", ctx, action="pull", stream="orc-missing", seconds=0.5)
    assert "find" in msg


def test_lsl_validates_arguments(ctx, pylsl):
    assert "stream" in err("lsl", ctx, action="push", samples=[[1.0]])
    assert "samples" in err("lsl", ctx, action="push", stream="s")
    assert "same number" in err("lsl", ctx, action="push", stream="s", samples=[[1.0], [1.0, 2.0]])
    assert "finite" in err("lsl", ctx, action="push", stream="s", samples=[[float("nan")]])
    assert "at most" in err("lsl", ctx, action="push", stream="s", samples=[[1.0]] * 5000)
    assert "stream or type" in err("lsl", ctx, action="pull")
    assert "seconds" in err("lsl", ctx, action="find", seconds=9999)
    assert "action" in err("lsl", ctx, action="listen")


def test_lsl_missing_liblsl_names_the_installs(pylsl, tmp_path):
    """A copy of the real pylsl package without its bundled liblsl is how a computer without the
    library looks (the child process imports that copy first)."""
    shutil.copytree(os.path.dirname(pylsl.__file__), tmp_path / "pylsl",
                    ignore=shutil.ignore_patterns("liblsl*", "__pycache__"))
    script = ("import asyncio, pathlib\n"
              "from orchestrator.tools import BUILTIN_TOOLS, ToolContext, ToolError\n"
              "try:\n"
              "    asyncio.run(BUILTIN_TOOLS['lsl'].fn(ToolContext(pathlib.Path('.')), action='find'))\n"
              "    print('FOUND')\n"
              "except ToolError as exc:\n"
              "    print('TOOLERROR', exc)\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": str(tmp_path), "PYLSL_LIB": ""})
    print(done.stdout, done.stderr[-500:])
    if "FOUND" in done.stdout:
        pytest.skip("a system-wide liblsl is installed, so its absence cannot be shown")
    assert "TOOLERROR" in done.stdout
    for hint in ("brew install", "apt-get install", "conda install"):
        assert hint in done.stdout
