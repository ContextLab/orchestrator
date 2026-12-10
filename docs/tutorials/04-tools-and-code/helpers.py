"""A custom tool and a function step for the write-and-test tutorial."""

from pathlib import Path


def count_lines(path: str, workspace: str) -> dict:
    """Count the non-empty lines of a file in the workspace."""
    lines = (Path(workspace) / path).read_text().splitlines()
    return {"path": path, "lines": sum(1 for line in lines if line.strip())}


def summarize(tests: dict) -> str:
    """The last line of pytest's output, e.g. '5 passed in 0.02s'."""
    lines = [line for line in tests["stdout"].splitlines() if line.strip()]
    return lines[-1] if lines else "(no output)"
