"""Deterministic parts of the code-review-with-tests demo.

The decisive step, whether a finding is confirmed, is `judge`: it reads pytest's own record of the
test run (collected count, phase, exception type), never a model's opinion.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
TARGET = HERE / "inputs" / "target.py"
REFERENCE = HERE / "inputs" / "reference_fixed.py"
SEEDED = HERE / "inputs" / "SEEDED_BUGS.md"

# Runs one test inside pytest and records, per phase, the outcome and the exception type.
_RUNNER = r"""
import json, sys, pytest
path, name, out = sys.argv[1:4]
rec = {"collected": 0, "reports": []}
class Recorder:
    def pytest_collection_finish(self, session):
        rec["collected"] = len(session.items)
    def pytest_collectreport(self, report):
        if report.failed:
            rec["reports"].append({"when": "collect", "outcome": "failed", "exception_type": None,
                                   "message": str(report.longrepr)[-1500:]})
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        rep = (yield).get_result()
        if rep.failed or call.when == "call":
            exc = call.excinfo
            rec["reports"].append({"when": call.when, "outcome": rep.outcome,
                                   "exception_type": exc.typename if exc else None,
                                   "message": str(exc.value)[:1000] if exc else None})
code = pytest.main(["-q", "-p", "no:cacheprovider", f"{path}::{name}"], plugins=[Recorder()])
rec["exit_code"] = int(code)
with open(out, "w") as f:
    json.dump(rec, f)
"""


def _run_one(cwd: Path, path: str, test_name: str) -> dict:
    out = Path(tempfile.mkstemp(suffix=".json")[1])
    try:
        proc = subprocess.run([sys.executable, "-c", _RUNNER, path, test_name, str(out)], cwd=cwd,
                              capture_output=True, text=True, timeout=120)
        rec = json.loads(out.read_text() or "{}")
    finally:
        out.unlink(missing_ok=True)
    rec.setdefault("collected", 0)
    rec.setdefault("reports", [])
    rec["output"] = (proc.stdout + proc.stderr)[-4000:]
    return rec


def setup(workspace: str) -> list[dict]:
    """Copy target.py into the workspace and split it into one review region per function."""
    shutil.copy(TARGET, Path(workspace) / "target.py")
    source = TARGET.read_text()
    lines = source.splitlines()
    return [{"function": n.name, "start_line": n.lineno, "end_line": n.end_lineno,
             "source": "\n".join(lines[n.lineno - 1:n.end_lineno])}
            for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]


def run_single_test(workspace: str, path: str, test_name: str) -> dict:
    """Run exactly one pytest test (path::test_name) in the workspace against the unmodified
    target.py. Returns collected (number of tests pytest found), reports (outcome and exception
    type for each phase that ran or failed) and the tail of pytest's output."""
    return _run_one(Path(workspace), path, test_name)


_FORBIDDEN = ("mock", "monkeypatch", "pytest.fail", "pytest.skip", "xfail", "assert False",
              "sys.modules", "importlib")


def test_code_problems(output: dict, finding: dict, functions: list[str]) -> list[str]:
    """Check on the test writer: one real test of the named function, importing it from target."""
    code, name = output["code"], output["test_name"]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"the test does not parse: {exc}"]
    problems = []
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    tests = [d.name for d in defs if d.name.startswith("test")]
    if tests != [name]:
        problems.append(f"write exactly one top-level test function named {name}; found {tests}")
    shadowed = [d.name for d in defs if d.name in functions]
    if shadowed:
        problems.append(f"do not redefine functions from target.py: {shadowed}")
    imports_target = any(isinstance(n, ast.ImportFrom) and n.module == "target" for n in tree.body) \
        or any(isinstance(n, ast.Import) and any(a.name == "target" for a in n.names) for n in tree.body)
    if not imports_target:
        problems.append("import the code under test from the module `target` (e.g. `from target import f`)")
    if finding["function"] not in code:
        problems.append(f"the test must call {finding['function']}(), the function named in the finding")
    problems += [f"do not use `{word}`: the test must exercise the real code directly"
                 for word in _FORBIDDEN if word in code]
    return problems


def judge(finding: dict, test: dict, result: dict) -> dict:
    """Decide from pytest's record alone whether the finding is confirmed.

    Confirmed only if pytest collected exactly one test, nothing failed outside the test body, and
    the test body failed with the exception type the test writer predicted before the run."""
    reports = result["reports"]
    call = next((r for r in reports if r["when"] == "call"), None)
    other = [r for r in reports if r["when"] != "call" and r["outcome"] == "failed"]
    if result["collected"] != 1 or other:
        where = other[0]["when"] if other else "collection"
        return {"status": "rejected", "reason": f"the test could not run cleanly (failed in {where})"}
    if call is None:
        return {"status": "rejected", "reason": "pytest did not run the test body"}
    if call["outcome"] == "passed":
        return {"status": "rejected", "reason": "the test passed: the suspected bug did not show"}
    if call["exception_type"] != test["expected_exception"]:
        return {"status": "rejected",
                "reason": f"the test failed with {call['exception_type']}, but the writer predicted "
                          f"{test['expected_exception']}: it failed for a different reason"}
    return {"status": "confirmed",
            "reason": f"failed as predicted with {call['exception_type']}: {call['message']}"[:600]}


def write_report(workspace: str, verified: list[dict]) -> dict:
    """Write report.md (confirmed findings with their reproducing tests, then rejected ones)."""
    confirmed = [v for v in verified if v["verdict"]["status"] == "confirmed"]
    rejected = [v for v in verified if v["verdict"]["status"] != "confirmed"]
    lines = ["# Code review: proven findings", "",
             f"{len(verified)} suspected bugs; {len(confirmed)} confirmed by a failing test, "
             f"{len(rejected)} rejected.", "", "## Confirmed", ""]
    for v in confirmed:
        f = v["finding"]
        lines += [f"### `{f['function']}`: {f['title']}", "", f["description"], "",
                  f"Evidence: {v['verdict']['reason']}", "", "```python", v["test"]["code"].rstrip(),
                  "```", ""]
    lines += ["## Rejected", ""]
    for v in rejected:
        f = v["finding"]
        lines += [f"- `{f['function']}`: {f['title']} ({v['verdict']['reason']})"]
    path = Path(workspace) / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return {"path": "report.md", "confirmed": len(confirmed), "rejected": len(rejected)}


def _seeded() -> list[dict]:
    rows = []
    for line in SEEDED.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[0].startswith("S") and cells[0][1:].isdigit():
            rows.append({"id": cells[0], "function": cells[1], "bug": cells[2]})
    return rows


def score(workspace: str, verified: list[dict]) -> dict:
    """Score confirmed findings against the seeded bugs.

    A seeded bug counts as found when a confirmed finding names its function AND that finding's
    test passes against reference_fixed.py (the same code with only the seeded bugs corrected), so
    the test demonstrably detects that bug rather than something else."""
    classified = []
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(REFERENCE, Path(tmp) / "target.py")
        for v in verified:
            if v["verdict"]["status"] != "confirmed":
                continue
            test_file = Path(workspace) / v["test_path"]
            shutil.copy(test_file, Path(tmp) / test_file.name)
            ref = _run_one(Path(tmp), test_file.name, v["test"]["test_name"])
            call = next((r for r in ref["reports"] if r["when"] == "call"), None)
            classified.append({"function": v["finding"]["function"], "title": v["finding"]["title"],
                               "passes_on_reference": bool(call and call["outcome"] == "passed")})
    seeded = _seeded()
    found = {c["function"] for c in classified if c["passes_on_reference"]}
    seeded_names = {s["function"] for s in seeded}
    return {
        "seeded_bugs_found": f"{len(found & seeded_names)}/{len(seeded)}",
        "per_bug": [{"id": s["id"], "function": s["function"], "found": s["function"] in found}
                    for s in seeded],
        "confirmed_findings": len(classified),
        "confirmed_explained_by_seeded_bugs": sum(c["passes_on_reference"] and c["function"] in seeded_names
                                                  for c in classified),
        "confirmed_not_explained": [c for c in classified
                                    if not (c["passes_on_reference"] and c["function"] in seeded_names)],
        "rejected_on_seeded_functions": sorted({v["finding"]["function"] for v in verified
                                                if v["verdict"]["status"] != "confirmed"
                                                and v["finding"]["function"] in seeded_names}),
    }
