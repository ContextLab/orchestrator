"""The run record: every event of a run, appended to ``<run_dir>/events.jsonl``.

The record is also what makes resuming possible: a finished leaf step whose path and input
fingerprint match an earlier run's ``step_done`` event is not executed again.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, TextIO


def fingerprint(*parts: Any) -> str:
    data = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()[:16]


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
        line = json.dumps(record, default=str, ensure_ascii=False)
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()

    def say(self, text: str) -> None:
        if self.echo is not None:
            print(text, file=self.echo, flush=True)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> RunLog:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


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
