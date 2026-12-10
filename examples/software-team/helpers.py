"""Deterministic parts of the software-team demo: loading the spec, checking the design and the
files the agents write, running pytest, and freezing the acceptance tests."""

from __future__ import annotations

import ast
import hashlib
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
ACCEPTANCE_DIR = "tests/acceptance"


def load_spec(spec_file: str) -> str:
    """Read the spec (a path relative to this demo folder, or absolute)."""
    return (HERE / spec_file).read_text()


def design_problems(output: dict, package: str) -> list[str]:
    """Check on the architect: a coherent, buildable list of modules."""
    modules = output["modules"]
    paths = [m["path"] for m in modules]
    tests = [m["test_path"] for m in modules]
    problems = []
    if not 2 <= len(modules) <= 8:
        problems.append(f"design 2 to 8 modules, not {len(modules)}")
    if f"{package}/__init__.py" not in paths:
        problems.append(f"include {package}/__init__.py, which exports the public API")
    for p in paths:
        if not (p.startswith(f"{package}/") and p.endswith(".py")):
            problems.append(f"module path {p!r} must be a .py file inside {package}/")
    for t in tests:
        if not re.fullmatch(r"tests/test_\w+\.py", t):
            problems.append(f"test path {t!r} must look like tests/test_<name>.py (not in tests/acceptance)")
    for label, items in (("module", paths), ("test", tests)):
        dupes = sorted({x for x in items if items.count(x) > 1})
        if dupes:
            problems.append(f"duplicate {label} paths: {dupes}")
    for m in modules:
        # accept dotted module names too: durationkit.parser -> durationkit/parser.py
        unknown = [d for d in m["depends_on"]
                   if d not in paths and d.replace(".", "/") + ".py" not in paths]
        if unknown:
            problems.append(f"{m['path']} depends_on must list file paths of modules in this design; "
                            f"unknown: {unknown}")
    return problems


def _parse_problems(workspace: Path, path: str) -> list[str]:
    file = workspace / path
    if not file.is_file():
        return [f"{path} was not written"]
    try:
        ast.parse(file.read_text())
    except SyntaxError as exc:
        return [f"{path} has a syntax error: {exc}"]
    return []


def module_written(output: dict, workspace: str, module: dict) -> list[str]:
    """Check on an engineer: the assigned module and its tests exist and parse."""
    ws = Path(workspace)
    problems = _parse_problems(ws, module["path"]) + _parse_problems(ws, module["test_path"])
    test_file = ws / module["test_path"]
    if test_file.is_file() and not re.search(r"^\s*def test_", test_file.read_text(), flags=re.M):
        problems.append(f"{module['test_path']} contains no test functions")
    return problems


def acceptance_written(output: dict, workspace: str, package: str) -> list[str]:
    """Check on the acceptance-test author: real tests of the package, written to tests/acceptance."""
    ws = Path(workspace)
    files = sorted((ws / ACCEPTANCE_DIR).glob("test_*.py"))
    if not files:
        return [f"write the tests as {ACCEPTANCE_DIR}/test_*.py"]
    problems = []
    count = 0
    for f in files:
        rel = str(f.relative_to(ws))
        problems += _parse_problems(ws, rel)
        text = f.read_text()
        count += len(re.findall(r"^\s*def test_", text, flags=re.M))
        if "mock" in text or "monkeypatch" in text:
            problems.append(f"{rel}: no mocks; test the real package")
        if package not in text:
            problems.append(f"{rel} does not import {package}")
    if count < 20:
        problems.append(f"write at least 20 test functions covering the whole spec (found {count})")
    return problems


def _hashes(workspace: Path) -> dict[str, str]:
    return {str(p.relative_to(workspace)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((workspace / ACCEPTANCE_DIR).rglob("*.py"))}


def freeze_acceptance(workspace: str) -> dict:
    """Record a hash of every acceptance-test file so later steps can prove they were not edited."""
    return _hashes(Path(workspace))


def acceptance_unchanged(output, workspace: str, hashes: dict) -> list[str]:
    """Check on the fixer: the acceptance tests are byte-identical to the frozen copy."""
    now = _hashes(Path(workspace))
    if now == hashes:
        return []
    changed = sorted(f for f in set(now) | set(hashes) if now.get(f) != hashes.get(f))
    return [f"the acceptance tests are frozen; restore {changed} exactly and fix the package instead"]


def _pytest(workspace: Path, args: list[str]) -> dict:
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args],
                          cwd=workspace, capture_output=True, text=True, timeout=600)
    out = proc.stdout + proc.stderr
    counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|errors?)\b", out)}
    return {"exit_code": proc.returncode, "passed": counts.get("passed", 0),
            "failed": counts.get("failed", 0), "errors": counts.get("error", 0) + counts.get("errors", 0),
            "summary": out.strip().splitlines()[-1] if out.strip() else "",
            "output": out[-15000:]}


def run_pytest(workspace: str, path: str) -> dict:
    """Run pytest on a path in the workspace ("tests" for everything, or one test file). Returns
    exit_code (0 = all passed), passed/failed/errors counts, a summary line and the output tail."""
    return _pytest(Path(workspace), [path])


def final_check(workspace: str, hashes: dict) -> dict:
    """Re-run every test and the acceptance tests alone; fail the run unless all pass and the
    acceptance tests are still the frozen ones."""
    ws = Path(workspace)
    problems = acceptance_unchanged(None, workspace, hashes)
    everything = _pytest(ws, ["tests"])
    acceptance = _pytest(ws, [ACCEPTANCE_DIR])
    if everything["exit_code"] != 0:
        problems.append(f"test suite fails: {everything['summary']}")
    if acceptance["exit_code"] != 0:
        problems.append(f"acceptance tests fail: {acceptance['summary']}")
    if problems:
        raise RuntimeError("; ".join(problems))
    return {"all_tests": everything["summary"], "acceptance_tests": acceptance["summary"],
            "acceptance_passed": acceptance["passed"],
            "unit_passed": everything["passed"] - acceptance["passed"],
            "files": sorted(str(p.relative_to(ws)) for p in ws.rglob("*.py") if "__pycache__" not in p.parts)}
