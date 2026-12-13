"""Device tools: a serial port, Bluetooth Low Energy and Lab Streaming Layer, all on this computer.

A device is not a workspace file, so these tools take a device name instead of a path, and check it
instead: ``serial_port`` opens only a character device (``/dev/tty*``, ``/dev/cu*``,
``/dev/serial/...`` or ``COMn``), never a regular file or a folder, so a "port" can never turn into a
file write. A pseudo-terminal (``/dev/ttysN``, ``/dev/ttyp*``, ``/dev/pts/N``) may be another terminal
window, so it is refused unless ``ORCHESTRATOR_SERIAL_ALLOW_PTY=1`` is set (for virtual serial ports
such as socat's). Bluetooth addresses must be a MAC address or a UUID and characteristics
must be UUIDs. Times and sizes are capped. They act on hardware but run no code: none is a code tool.

``data`` for ``serial_port`` and ``bluetooth`` is UTF-8 text, or hexadecimal bytes after a ``hex:``
prefix (``hex:00 ff 7e``); a text that itself starts with ``hex:`` is sent as text after a ``text:``
prefix. Bytes read are returned as text when they decode as UTF-8, and as hexadecimal otherwise
(``encoding`` says which).
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import stat
import time
from typing import Any

from .._lazy import lazy_import
from .core import MAX_OUTPUT_CHARS, ToolError, ToolSpec, tool_from_function

MAX_SECONDS = 60.0
MAX_BYTES = 4096  # one write or read
MAX_SAMPLES = 1000  # one push or pull
MAX_CHANNELS = 64
MAX_NOTIFICATIONS = 200
MIN_BAUDRATE, MAX_BAUDRATE = 50, 4_000_000
# pseudo-terminals: on macOS /dev/ttysN are other Terminal windows, where someone may type a password
_PTY = re.compile(r"/dev/(?:ttys\d+|ttyp[0-9a-z]*|pts/\d+)\Z")
ALLOW_PTY_ENV = "ORCHESTRATOR_SERIAL_ALLOW_PTY"
_DEVICE = re.compile(r"/dev/(?:(?:tty|cu)[^/\x00]*|pts/\d+|serial/by-(?:id|path)/[^/\x00]+)\Z|COM\d{1,3}\Z")
_MAC = re.compile(r"(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\Z")
_UUID = re.compile(r"[0-9A-Fa-f]{8}-(?:[0-9A-Fa-f]{4}-){3}[0-9A-Fa-f]{12}\Z")
_SHORT_UUID = re.compile(r"[0-9A-Fa-f]{4}\Z")
_BLUETOOTH_BASE = "0000{}-0000-1000-8000-00805f9b34fb"
_LSL_HELP = ("liblsl, the C library under pylsl, is missing. Install it with "
             "`brew install labstreaminglayer/tap/lsl` (macOS), `apt-get install -y liblsl-dev` "
             "(Debian/Ubuntu) or `conda install -c conda-forge liblsl`")


def _seconds(value: float, name: str, *, lowest: float = 0.0) -> float:
    if (not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value)
            or not lowest <= value <= MAX_SECONDS):
        raise ToolError(f"{name} must be a number from {lowest:g} to {MAX_SECONDS:g}: use a value in range")
    return float(value)


def _action(action: str, allowed: tuple[str, ...]) -> None:
    if action not in allowed:
        raise ToolError(f"unknown action '{action}': use one of {', '.join(allowed)}")


def _encode(data: str | None, what: str) -> bytes:
    """The bytes ``data`` means: text (UTF-8), ``text:`` text, or ``hex:`` hexadecimal."""
    if data is None or data == "":
        raise ToolError(f"{what} needs data: give text, or 'hex:' followed by hexadecimal bytes")
    if data.startswith("hex:"):
        digits = re.sub(r"[\s:,-]", "", data[4:])
        try:
            raw = bytes.fromhex(digits)
        except ValueError:
            raise ToolError("data after 'hex:' must be hexadecimal bytes such as 'hex:00 ff 7e': "
                            "fix the digits (two per byte)") from None
        if not raw:
            raise ToolError("data after 'hex:' is empty: give at least one byte")
    else:
        raw = (data[5:] if data.startswith("text:") else data).encode()
    if len(raw) > MAX_BYTES:
        raise ToolError(f"data is too long ({len(raw)} bytes, at most {MAX_BYTES}): send it in pieces")
    return raw


def _decode(raw: bytes) -> tuple[str, str]:
    """``(text, "text")`` when ``raw`` is UTF-8, else ``(hex, "hex")``."""
    try:
        return raw.decode(), "text"
    except UnicodeDecodeError:
        return raw.hex(), "hex"


# ---------------------------------------------------------------------------- serial_port
def _serial_device(port: str | None) -> str:
    if not port:
        raise ToolError("this action needs port: call serial_port with action 'list' to see the ports")
    if not _DEVICE.fullmatch(port):
        raise ToolError(f"'{port}' is not a serial device name: use /dev/tty*, /dev/cu*, /dev/pts/N or "
                        "COMn, as shown by serial_port with action 'list'")
    if _PTY.fullmatch(port) and os.environ.get(ALLOW_PTY_ENV) != "1":
        raise ToolError(f"{port} is a pseudo-terminal, which may be another terminal window (reading it "
                        "could capture what someone types there): use a real serial device, or set "
                        f"{ALLOW_PTY_ENV}=1 in the environment to allow ptys (for a virtual serial port)")
    if not (os.name == "nt" and port.startswith("COM")):
        try:
            info = os.stat(port)
        except OSError:
            raise ToolError(f"cannot find serial device {port}: plug it in and call serial_port with "
                            "action 'list' to see the ports") from None
        if not stat.S_ISCHR(info.st_mode):
            raise ToolError(f"{port} is not a serial device (it is not a character device): "
                            "call serial_port with action 'list' to see the ports")
        if port == "/dev/tty" or any(_is_own_terminal(fd, info) for fd in (0, 1, 2)):
            raise ToolError(f"{port} is a terminal this program is running in: opening it as a serial "
                            "port would change its settings and steal keystrokes; use a USB or "
                            "Bluetooth serial device from action 'list'")
    return port


def _is_own_terminal(fd: int, port_info: os.stat_result) -> bool:
    try:
        return os.isatty(fd) and os.fstat(fd).st_rdev == port_info.st_rdev
    except OSError:
        return False


def _serial_io(action: str, port: str, baudrate: int, raw: bytes, timeout: float) -> dict[str, Any]:
    serial = lazy_import("serial", "devices", "talk to a serial port")
    saved = None  # pyserial leaves ECHO and ICANON off: put the terminal settings back afterwards
    guard = -1
    if os.name != "nt" and not port.startswith("COM"):
        import termios
        try:
            guard = os.open(port, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
            saved = termios.tcgetattr(guard)
        except (OSError, termios.error):
            saved = None  # not a terminal (or not openable: pyserial then reports why)
    try:
        with serial.Serial(port, baudrate, timeout=timeout, write_timeout=max(timeout, 1.0)) as conn:
            if action == "write":
                written = conn.write(raw)
                return {"written": written}
            deadline = time.monotonic() + timeout
            got = conn.read(1)  # waits up to the timeout for the first byte
            while got and len(got) < MAX_BYTES:  # then takes what follows until the line goes quiet
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                conn.timeout = min(0.1, left)
                more = conn.read(min(conn.in_waiting or 1, MAX_BYTES - len(got)))
                if not more:
                    break
                got += more
    except (serial.SerialException, OSError, ValueError) as exc:
        raise ToolError(f"cannot {action} serial port {port}: {exc}: check the port, the baudrate and "
                        "that no other program has it open") from None
    finally:
        if guard >= 0:
            if saved is not None:
                termios.tcsetattr(guard, termios.TCSANOW, saved)
            os.close(guard)
    text, encoding = _decode(got)
    return {"data": text, "encoding": encoding, "bytes": len(got)}


def _serial_ports() -> dict[str, Any]:
    list_ports = lazy_import("serial.tools.list_ports", "devices", "list serial ports")
    return {"ports": [{"device": p.device, "description": p.description, "hwid": p.hwid}
                      for p in sorted(list_ports.comports())]}


async def serial_port(action: str, port: str | None = None, baudrate: int = 9600, data: str | None = None,
                      timeout: float = 2.0) -> dict[str, Any]:
    """Talk to a serial port (pyserial). Actions: 'list' (the ports: {ports: [{device, description,
    hwid}]}); 'write' (send `data`: {written}); 'read' (wait up to `timeout` seconds for bytes, then
    return what has arrived, at most 4096 bytes: {data, encoding, bytes}; nothing arriving gives
    data ''). `port` is a device such as /dev/cu.usbserial-0001, /dev/ttyUSB0 or COM3; only character
    devices are opened, never files. A pseudo-terminal (/dev/ttysN, /dev/ttyp*, /dev/pts/N) may be
    another terminal window, so it is refused unless ORCHESTRATOR_SERIAL_ALLOW_PTY=1 is set in the
    environment (for a virtual serial port such as socat's). `data` is text, or 'hex:' followed by
    hexadecimal bytes ('hex:00 ff 7e'); start text that begins with 'hex:' with 'text:'. Read bytes
    come back as text when they are UTF-8 (encoding 'text') and as hexadecimal otherwise (encoding
    'hex'). `timeout` is 0 to 60 seconds, `baudrate` 50 to 4000000. Needs the `devices` extra."""
    _action(action, ("list", "write", "read"))
    if action == "list":
        return await asyncio.to_thread(_serial_ports)
    device = _serial_device(port)
    if (not isinstance(baudrate, int) or isinstance(baudrate, bool)
            or not MIN_BAUDRATE <= baudrate <= MAX_BAUDRATE):
        raise ToolError(f"baudrate must be a whole number from {MIN_BAUDRATE} to {MAX_BAUDRATE}: "
                        "use the rate the device is set to (often 9600 or 115200)")
    wait = _seconds(timeout, "timeout")
    if action == "read" and data is not None:
        raise ToolError("read takes no data: leave data out (use write to send)")
    raw = _encode(data, "write") if action == "write" else b""
    return await asyncio.to_thread(_serial_io, action, device, baudrate, raw, wait)


# ---------------------------------------------------------------------------- bluetooth
def _address(address: str | None) -> str:
    if not address:
        raise ToolError("this action needs address: scan first (action 'scan') and use a device's address")
    if not (_MAC.fullmatch(address) or _UUID.fullmatch(address)):
        raise ToolError(f"'{address}' is not a Bluetooth address: use a MAC address such as "
                        "AA:BB:CC:DD:EE:FF (Linux, Windows) or a UUID (macOS), as returned by scan")
    return address


def _characteristic(characteristic: str | None) -> str:
    if not characteristic:
        raise ToolError("this action needs characteristic: give its UUID (16-bit such as '2a00', or "
                        "128-bit)")
    if _SHORT_UUID.fullmatch(characteristic):
        return _BLUETOOTH_BASE.format(characteristic.lower())
    if not _UUID.fullmatch(characteristic):
        raise ToolError(f"'{characteristic}' is not a UUID: give the characteristic as a 16-bit UUID "
                        "such as '2a00' or a 128-bit UUID")
    return characteristic


async def _ble(action: str, seconds: float, work: Any) -> dict[str, Any]:
    """Run ``work()`` (a coroutine function) and turn a Bluetooth failure into a ToolError."""
    bleak = lazy_import("bleak", "devices", "use Bluetooth Low Energy")
    try:
        return await asyncio.wait_for(work(bleak), seconds)
    except TimeoutError:
        raise ToolError(f"Bluetooth {action} timed out after {seconds:g}s: move the device closer, "
                        "check that it is on and not connected elsewhere, or raise seconds") from None
    except (bleak.exc.BleakError, OSError) as exc:
        raise ToolError(f"Bluetooth {action} failed: {exc}: check that Bluetooth is on, that this "
                        "program may use it (macOS: System Settings > Privacy & Security > Bluetooth) and "
                        "that the address is current") from None


async def bluetooth(action: str, address: str | None = None, characteristic: str | None = None,
                    data: str | None = None, seconds: float = 5.0) -> dict[str, Any]:
    """Bluetooth Low Energy (bleak). Actions: 'scan' (listen `seconds` for devices, strongest first:
    {devices: [{address, name, rssi}]}; none in range gives []); 'read' (read a GATT `characteristic`
    of the device at `address`: {value, encoding}); 'write' (write `data` to the characteristic:
    {written}); 'subscribe' (collect the characteristic's notifications for `seconds`, at most 200:
    {notifications: [{seconds, value, encoding}]}). `address` is a MAC address (Linux, Windows) or a
    UUID (macOS), as scan shows. `characteristic` is a UUID, 16-bit ('2a00') or 128-bit. `data` is
    text, or 'hex:' followed by hexadecimal bytes; values come back as text when UTF-8, else
    hexadecimal. `seconds` is 0 to 60 (connecting counts toward it for read, write and subscribe).
    Needs the `devices` extra and a Bluetooth adapter this program may use."""
    _action(action, ("scan", "read", "write", "subscribe"))
    wait = _seconds(seconds, "seconds", lowest=0.5 if action == "scan" else 1.0)
    if action == "scan":
        async def scan(bleak: Any) -> dict[str, Any]:
            found = await bleak.BleakScanner.discover(timeout=wait, return_adv=True)
            devices = [{"address": dev.address, "name": dev.name or adv.local_name or "", "rssi": adv.rssi}
                       for dev, adv in found.values()]
            return {"devices": sorted(devices, key=lambda d: d["rssi"], reverse=True)}
        return await _ble(action, wait + 15, scan)
    target, uuid = _address(address), _characteristic(characteristic)
    payload = _encode(data, "write") if action == "write" else b""
    if action != "write" and data is not None:
        raise ToolError(f"{action} takes no data: leave data out")

    async def use(bleak: Any) -> dict[str, Any]:
        async with bleak.BleakClient(target, timeout=wait) as client:
            if action == "read":
                text, encoding = _decode(bytes(await client.read_gatt_char(uuid)))
                return {"value": text, "encoding": encoding}
            if action == "write":
                await client.write_gatt_char(uuid, payload, response=True)
                return {"written": len(payload)}
            start = time.monotonic()
            notes: list[dict[str, Any]] = []

            def on_notify(_char: Any, value: bytearray) -> None:
                if len(notes) < MAX_NOTIFICATIONS:
                    text, encoding = _decode(bytes(value))
                    notes.append({"seconds": round(time.monotonic() - start, 3), "value": text,
                                  "encoding": encoding})

            await client.start_notify(uuid, on_notify)
            await asyncio.sleep(wait)
            await client.stop_notify(uuid)
            return {"notifications": notes}

    return await _ble(action, wait * 2 + 30, use)


# ---------------------------------------------------------------------------- lsl
def _pylsl() -> Any:
    try:
        return lazy_import("pylsl", "devices", "use Lab Streaming Layer")
    except (RuntimeError, OSError) as exc:  # pylsl raises RuntimeError when liblsl cannot be loaded
        raise ToolError(f"{str(exc).splitlines()[0]}: {_LSL_HELP}.") from None


def _lsl_summary(info: Any) -> dict[str, Any]:
    return {"name": info.name(), "type": info.type(), "channels": info.channel_count(),
            "rate": info.nominal_srate(), "source_id": info.source_id()}


def _lsl_find(pylsl: Any, stream: str | None, kind: str | None, wait: float) -> list[Any]:
    if stream:
        found = pylsl.resolve_byprop("name", stream, minimum=1, timeout=wait)
    elif kind:
        found = pylsl.resolve_byprop("type", kind, minimum=1, timeout=wait)
    else:
        found = pylsl.resolve_streams(wait_time=wait)
    return [i for i in found if (not stream or i.name() == stream) and (not kind or i.type() == kind)]


def _lsl_pull(pylsl: Any, stream: str | None, kind: str | None, wait: float) -> dict[str, Any]:
    if not stream and not kind:
        raise ToolError("pull needs stream or type: name the stream (see action 'find')")
    infos = _lsl_find(pylsl, stream, kind, max(wait, 1.0))
    if not infos:
        raise ToolError(f"no LSL stream named {stream or kind!r} was found: call lsl with action 'find' "
                        "to see the streams on this network, and start the sender first")
    info = infos[0]
    if info.channel_format() == pylsl.cf_string:
        raise ToolError(f"stream {info.name()!r} carries text, not numbers: only numeric streams can "
                        "be pulled")
    if info.channel_count() > MAX_CHANNELS:
        raise ToolError(f"stream {info.name()!r} has {info.channel_count()} channels: pull handles at "
                        f"most {MAX_CHANNELS}")
    inlet = pylsl.StreamInlet(info, max_buflen=60)
    try:
        inlet.open_stream(timeout=max(wait, 1.0))
        samples: list[list[float]] = []
        stamps: list[float] = []
        end = time.monotonic() + wait
        while len(samples) < MAX_SAMPLES and time.monotonic() < end:
            chunk, times = inlet.pull_chunk(timeout=min(0.1, max(end - time.monotonic(), 0.0)),
                                            max_samples=MAX_SAMPLES - len(samples))
            samples.extend([float(v) if math.isfinite(v) else None for v in row] for row in chunk)
            stamps.extend(times)
    finally:
        inlet.close_stream()
    truncated = len(samples) >= MAX_SAMPLES
    while len(samples) > 1 and len(str(samples)) + len(str(stamps)) > MAX_OUTPUT_CHARS:
        samples, stamps = samples[:len(samples) // 2], stamps[:len(samples) // 2]  # always shrinks
        truncated = True
    return {"stream": info.name(), "channels": info.channel_count(), "rate": info.nominal_srate(),
            "samples": samples, "timestamps": stamps, "truncated": truncated}


def _lsl_rows(samples: list[list[float]] | None) -> list[list[float]]:
    if not samples:
        raise ToolError("push needs samples: a list of rows, one number per channel, e.g. [[1.0, 2.0]]")
    if len(samples) > MAX_SAMPLES:
        raise ToolError(f"push takes at most {MAX_SAMPLES} samples at a time ({len(samples)} given): "
                        "push them in several calls")
    width = len(samples[0]) if isinstance(samples[0], list) else 0
    if not 1 <= width <= MAX_CHANNELS:
        raise ToolError(f"each sample needs 1 to {MAX_CHANNELS} numbers: give a list of rows of numbers")
    for row in samples:
        if not isinstance(row, list) or len(row) != width:
            raise ToolError("every sample must be a list with the same number of values: "
                            f"expected {width} per row")
        for v in row:
            if not isinstance(v, int | float) or isinstance(v, bool) or not math.isfinite(v):
                raise ToolError(f"every sample value must be a finite number (got {v!r}): remove "
                                "NaN, infinity and text")
    return [[float(v) for v in row] for row in samples]


def _lsl_push(pylsl: Any, stream: str | None, kind: str | None, samples: list[list[float]] | None,
              wait: float) -> dict[str, Any]:
    if not stream:
        raise ToolError("push needs stream: the name for the new LSL stream")
    if len(stream) > 256 or (kind and len(kind) > 256):
        raise ToolError("stream and type names are limited to 256 characters: use shorter names")
    rows = _lsl_rows(samples)
    info = pylsl.StreamInfo(stream, kind or "Data", len(rows[0]), pylsl.IRREGULAR_RATE, pylsl.cf_float32,
                            f"orchestrator-{stream}")
    outlet = pylsl.StreamOutlet(info)
    try:
        if not outlet.wait_for_consumers(wait):  # samples pushed to nobody are lost
            raise ToolError(f"no inlet connected to stream {stream!r} within {wait:g}s: start the "
                            "receiving program first, or raise seconds")
        outlet.push_chunk(rows)
        time.sleep(0.3)  # let the connected inlets collect the chunk before the outlet closes
    finally:
        del outlet
    return {"pushed": len(rows), "stream": stream, "channels": len(rows[0])}


async def lsl(action: str, stream: str | None = None, type: str | None = None,
              samples: list[list[float]] | None = None, seconds: float = 2.0) -> dict[str, Any]:
    """Lab Streaming Layer (pylsl) on the local network. Actions: 'find' (look for streams for up to
    `seconds`, optionally only those with this `stream` name or `type`: {streams: [{name, type,
    channels, rate, source_id}]}; none gives []); 'pull' (connect to the stream called `stream` (or
    of `type`) and collect its numeric samples for `seconds`, at most 1000: {stream, channels, rate,
    samples, timestamps, truncated; NaN or infinity
    is null}; only samples sent after the connection arrive); 'push' (make a
    new float stream called `stream`, wait up to `seconds` for a receiver to connect, send `samples`
    (rows of one number per channel, at most 1000 rows of 64) and close it: {pushed, stream,
    channels}; with no receiver it is an error, because the samples would be lost). `seconds` is 0
    to 60. Needs the `devices` extra and the liblsl library (bundled by the pylsl wheel on most
    systems)."""
    _action(action, ("find", "pull", "push"))
    wait = _seconds(seconds, "seconds")
    pylsl = _pylsl()
    if action == "find":
        found = await asyncio.to_thread(_lsl_find, pylsl, stream, type, wait)
        return {"streams": [_lsl_summary(i) for i in found]}
    if action == "pull":
        return await asyncio.to_thread(_lsl_pull, pylsl, stream, type, wait)
    return await asyncio.to_thread(_lsl_push, pylsl, stream, type, samples, wait)


TOOLS: list[ToolSpec] = [tool_from_function(fn.__name__, fn) for fn in (serial_port, bluetooth, lsl)]
CODE: set[str] = set()  # they act on hardware and the local network but run no code


# what the tools need: optional libraries (the extras of pyproject.toml, imported with lazy_import)
# and programs that must be installed (found with system_program); tests/test_docs.py checks them
EXTRAS: dict[str, tuple[str, ...]] = {
    "serial_port": ("devices",),
    "bluetooth": ("devices",),
    "lsl": ("devices",),
}
