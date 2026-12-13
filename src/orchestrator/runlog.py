"""The run record: every event of a run, appended to ``<run_dir>/events.jsonl``.

Values of environment variables named ``*_KEY``, ``*_TOKEN`` or ``*_SECRET`` (8 or more characters)
never reach the record: wherever one appears it is written as ``[redacted:NAME]``.

The record is also what makes resuming possible: a finished leaf step whose path and input
fingerprint match an earlier run's ``step_done`` event is not executed again.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, TextIO


def fingerprint(*parts: Any) -> str:
    data = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()[:16]


SECRET_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET")
MIN_SECRET_CHARS = 8  # shorter values are too likely to match ordinary text


_REGISTERED: dict[str, str] = {}  # name -> value, for the life of the process


def register_secret(name: str, value: str) -> None:
    """Treat ``value`` like the value of a ``*_KEY`` variable from now on (the environment variable
    ``name`` is not named like one, but a tool sent its value somewhere)."""
    _REGISTERED[name] = value


# ordinary variables a value may be taken from: not hidden, or every home path would be [redacted:HOME]
# (and every locale variable, LC_*)
NOT_SECRET = frozenset({"HOME", "PATH", "PWD", "OLDPWD", "USER", "LOGNAME", "SHELL", "LANG", "TMPDIR",
                        "TEMP", "TMP", "TERM", "HOSTNAME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
                        "XDG_DATA_HOME", "VIRTUAL_ENV", "CONDA_PREFIX"})


def register_env_secret(name: str, value: str) -> None:
    """Register the value of environment variable ``name``, which a tool sent somewhere, as a secret,
    unless the variable is an ordinary one (NOT_SECRET or LC_*)."""
    if name not in NOT_SECRET and not name.startswith("LC_"):
        register_secret(name, value)


def secrets_in_environment() -> list[tuple[str, str]]:
    """(name, value) of each environment variable whose name ends in _KEY, _TOKEN or _SECRET, and of
    each registered secret, whose value has at least 8 characters; longest values first, so a value
    that contains another is replaced whole."""
    found = [(k, v) for k, v in os.environ.items() if k.upper().endswith(SECRET_SUFFIXES)]
    found += _REGISTERED.items()
    found = [(k, v) for k, v in found if len(v) >= MIN_SECRET_CHARS]
    return sorted(found, key=lambda kv: -len(kv[1]))


def redact(value: Any, secrets: list[tuple[str, str]]) -> Any:
    """``value`` (JSON data) with every occurrence of a secret's value replaced by [redacted:NAME]."""
    if isinstance(value, str):
        for name, secret in secrets:
            if secret in value:
                value = value.replace(secret, f"[redacted:{name}]")
        return value
    if isinstance(value, list):
        return [redact(v, secrets) for v in value]
    if isinstance(value, dict):
        return {redact(k, secrets): redact(v, secrets) for k, v in value.items()}
    return value


class RunLog:
    def __init__(self, run_dir: Path, *, echo: TextIO | None = sys.stderr):
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "events.jsonl"
        self._file = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self.echo = echo
        self.started = time.time()

    def event(self, name: str, /, **data: Any) -> None:
        record = {"t": round(time.time() - self.started, 3), "event": name, **data}
        secrets = secrets_in_environment()  # read now: the environment can change during a run
        if secrets:  # through JSON first, so values written with default=str are redacted too
            plain = json.loads(json.dumps(record, default=str, ensure_ascii=False))
            record = redact(plain, secrets)
            if name == "step_done" and record != plain:
                record.pop("fingerprint", None)  # a redacted output must not be reused on resume
        line = json.dumps(record, default=str, ensure_ascii=False)
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()

    def say(self, text: str) -> None:
        if self.echo is not None:
            print(redact(text, secrets_in_environment()), file=self.echo, flush=True)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> RunLog:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def run_ending(run_dir: Path) -> str | None:
    """How the latest run recorded in ``run_dir`` (the one after the last ``run_start``: a resume adds
    to the record) ended: ``done``, ``failed`` or ``interrupted`` (its ``run_done``, ``run_failed`` or
    ``run_interrupted`` event), or None when it has none of them (it was killed, or is still
    running)."""
    ending = None
    with (run_dir / "events.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            try:
                event = json.loads(line).get("event", "")
            except json.JSONDecodeError:
                continue  # a run killed mid-write leaves a partial last line
            if event == "run_start":
                ending = None
            elif event in ("run_done", "run_failed", "run_interrupted"):
                ending = event.removeprefix("run_")
    return ending


def load_completed(run_dir: Path) -> dict[str, tuple[str, Any]]:
    """Map step path -> (fingerprint, output) for every step that finished in an earlier run."""
    path = run_dir / "events.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no run record at {path}")
    done: dict[str, tuple[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # a run killed mid-write leaves a partial last line
            if record.get("event") == "step_done" and "fingerprint" in record:
                done[record["path"]] = (record["fingerprint"], record.get("output"))
    return done
