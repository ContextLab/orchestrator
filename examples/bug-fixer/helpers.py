"""Deterministic parts of the bug-fixer demo: copying the repo, running pytest, guarding the tests,
computing the diff and scoring against the seeded-bug list. No model is involved here."""

from __future__ import annotations

import ast
import difflib
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
ORIGINAL = HERE / "inputs" / "repo"
HIDDEN_TESTS = HERE / "inputs" / "hidden_tests"
SEEDED = HERE / "inputs" / "SEEDED_BUGS.md"


def _files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _test_hashes(root: Path) -> dict[str, str]:
    return {f: _sha(root / f) for f in _files(root) if f.startswith("tests/")}


def setup(workspace: str) -> dict:
    """Copy inputs/repo into the workspace as repo/ and record a hash of every test file."""
    target = Path(workspace) / "repo"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(ORIGINAL, target, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    return {"files": _files(target), "test_hashes": _test_hashes(target)}


def _pytest(cwd: Path, args: list[str]) -> dict:
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args],
                          cwd=cwd, capture_output=True, text=True, timeout=300)
    out = proc.stdout + proc.stderr
    counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|error|errors)\b", out)}
    failing = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", out, flags=re.M)))
    summary = out.strip().splitlines()[-1] if out.strip() else ""
    return {"exit_code": proc.returncode, "passed": counts.get("passed", 0),
            "failed": counts.get("failed", 0), "errors": counts.get("error", 0) + counts.get("errors", 0),
            "failing_tests": failing, "summary": summary, "output": out[-12000:]}


def run_repo_tests(workspace: str, path: str = "repo") -> dict:
    """Run pytest in the given folder of the workspace (default: repo). Returns exit_code (0 means
    every test passed), passed/failed/errors counts, failing_tests (node ids), a one-line summary
    and the tail of pytest's output."""
    cwd = (Path(workspace) / path).resolve()
    if not cwd.is_relative_to(Path(workspace).resolve()):
        raise ValueError("path must stay inside the workspace")
    return _pytest(cwd, [])


def tests_untouched(output, workspace: str, hashes: dict) -> list[str]:
    """Check: every test file is byte-identical to the original, and none was added or removed."""
    now = _test_hashes(Path(workspace) / "repo")
    problems = [f"{f} was modified; you may not edit tests, revert it and fix the library code"
                for f, h in hashes.items() if now.get(f) not in (None, h)]
    problems += [f"{f} was deleted; restore it" for f in hashes if f not in now]
    problems += [f"{f} is a new test file; remove it" for f in now if f not in hashes]
    return problems


def verify_tests_untouched(workspace: str, hashes: dict) -> dict:
    """Function step: fail the run if any test file differs from the original."""
    problems = tests_untouched(None, workspace, hashes)
    if problems:
        raise RuntimeError("; ".join(problems))
    return {"unchanged": True, "test_files": sorted(hashes)}


def run_hidden_tests(workspace: str) -> dict:
    """Run held-out tests (never shown to the agents) against a copy of the repaired library."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        shutil.copytree(Path(workspace) / "repo", repo, ignore=shutil.ignore_patterns("tests"))
        shutil.copytree(HIDDEN_TESTS, repo / "hidden_tests")
        result = _pytest(repo, ["hidden_tests"])
    return {k: result[k] for k in ("exit_code", "passed", "failed", "errors", "failing_tests", "summary")}


def diff(workspace: str) -> str:
    """Unified diff of the original repo against the repaired one."""
    repaired = Path(workspace) / "repo"
    chunks = []
    for f in sorted(set(_files(ORIGINAL)) | set(_files(repaired))):
        a = (ORIGINAL / f).read_text().splitlines(keepends=True) if (ORIGINAL / f).exists() else []
        b = (repaired / f).read_text().splitlines(keepends=True) if (repaired / f).exists() else []
        chunks.extend(difflib.unified_diff(a, b, f"a/{f}", f"b/{f}"))
    return "".join(chunks)


def touched_functions(workspace: str) -> list[str]:
    """Names of top-level functions in the original code whose lines the repair changed."""
    repaired = Path(workspace) / "repo"
    touched: set[str] = set()
    for f in _files(ORIGINAL):
        if f.startswith("tests/") or not (repaired / f).exists():
            continue
        old = (ORIGINAL / f).read_text()
        new = (repaired / f).read_text()
        spans = [(n.name, n.lineno, n.end_lineno) for n in ast.parse(old).body
                 if isinstance(n, ast.FunctionDef)]
        matcher = difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False)
        for tag, i1, i2, _, _ in matcher.get_opcodes():
            if tag == "equal":
                continue
            first, last = i1 + 1, max(i2, i1 + 1)  # 1-based lines of the old file
            touched.update(name for name, a, b in spans if a <= last and first <= b)
    return sorted(touched)


def explanations_cover_diff(output, workspace: str) -> list[str]:
    """Check: the explanation names exactly the functions the diff changed."""
    changed = set(touched_functions(workspace))
    named = {e["function"] for e in output}
    problems = [f"the diff changes {f}() but there is no explanation for it" for f in changed - named]
    problems += [f"{f}() is explained but the diff does not change it" for f in named - changed]
    return problems


def seeded_bugs() -> list[dict]:
    rows = []
    for line in SEEDED.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and re.fullmatch(r"B\d+", cells[0]):
            rows.append(dict(zip(["id", "file", "function", "bug", "fix"], cells, strict=True)))
    return rows


def score(workspace: str, final: dict, hidden: dict) -> dict:
    """Compare the repair with the seeded-bug list: which seeded functions were changed, which other
    functions were changed, and whether the visible and hidden suites pass."""
    changed = set(touched_functions(workspace))
    bugs = [{"id": b["id"], "function": b["function"], "changed": b["function"] in changed}
            for b in seeded_bugs()]
    seeded_names = {b["function"] for b in bugs}
    return {
        "seeded_functions_changed": f"{sum(b['changed'] for b in bugs)}/{len(bugs)}",
        "bugs": bugs,
        "other_functions_changed": sorted(changed - seeded_names),
        "visible_tests": final["summary"],
        "hidden_tests": hidden["summary"],
    }
