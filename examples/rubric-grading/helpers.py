"""Function steps and the custom tool for the rubric-grading demo."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import correlation, mean

HERE = Path(__file__).parent
INPUTS = HERE / "inputs"
HIDDEN_TESTS = INPUTS / "hidden" / "reference_tests.py"


def stage(workspace: Path) -> dict:
    """Copy the assignment, rubric and submissions (not the hidden tests) into the workspace."""
    workspace = Path(workspace)
    shutil.copytree(INPUTS / "submissions", workspace / "submissions", dirs_exist_ok=True)
    return {
        "assignment": (INPUTS / "assignment.md").read_text(),
        "rubric": (INPUTS / "rubric.md").read_text(),
        "submissions": sorted(f"submissions/{p.name}" for p in (INPUTS / "submissions").glob("*.py")),
    }


def run_hidden_tests(path: str, workspace: Path) -> dict:
    """Run the hidden reference tests on one submission; returns passed, total and failures."""
    target = (Path(workspace) / path).resolve()
    proc = subprocess.run([sys.executable, "-I", str(HIDDEN_TESTS), str(target)],
                          capture_output=True, text=True, timeout=60, cwd=workspace)
    if proc.returncode != 0:
        raise RuntimeError(f"the test runner failed on {path}: {proc.stderr[-500:]}")
    return json.loads(proc.stdout)


def _test_points(tests: dict) -> dict:
    """The rubric's functional criteria, scored by the hidden tests instead of by a grader."""
    correctness = 6 * tests["valid_passed"] / tests["valid_total"]
    error_handling = 2 * tests["invalid_passed"] / tests["invalid_total"]
    return {"correctness": correctness, "error_handling": error_handling,
            "functional": correctness + error_handling}


def agreement(rows: list[dict], workspace: Path) -> dict:
    """Compare the final LLM grades with the hidden-test scores and write grades.md."""
    tests = [_test_points(r["tests"]) for r in rows]
    llm = [r["final"]["correctness"] + r["final"]["error_handling"] for r in rows]
    lines = [
        "| submission | valid / invalid tests passed | test points (of 8) | grader A | grader B | "
        "adjudicated | final correctness + error handling (of 8) | final total (of 10) |",
        "|-|-|-|-|-|-|-|-|",
    ]
    for r, t, f in zip(rows, tests, llm, strict=True):
        lines.append(
            f"| {Path(r['submission']).name} | {r['tests']['valid_passed']}/{r['tests']['valid_total']}"
            f" / {r['tests']['invalid_passed']}/{r['tests']['invalid_total']} | "
            f"{t['functional']:.1f} | {r['grader_a']['total']} | {r['grader_b']['total']} | "
            f"{'yes' if r['adjudicated'] else 'no'} | {f:g} | {r['final']['total']:g} |")

    def r_of(key_llm: str, key_test: str) -> float:
        return round(correlation([r["final"][key_llm] for r in rows], [t[key_test] for t in tests]), 3)

    summary = {
        "submissions": len(rows),
        "adjudicated": sum(1 for r in rows if r["adjudicated"]),
        "pearson_r_functional": round(correlation(llm, [t["functional"] for t in tests]), 3),
        "pearson_r_correctness": r_of("correctness", "correctness"),
        "pearson_r_error_handling": r_of("error_handling", "error_handling"),
        "mean_abs_diff_functional_points": round(mean(abs(a - t["functional"])
                                                      for a, t in zip(llm, tests, strict=True)), 2),
        "grader_a_vs_b_mean_abs_diff": round(mean(abs(r["grader_a"]["total"] - r["grader_b"]["total"])
                                                  for r in rows), 2),
    }
    lines += ["", *(f"- {k}: {v}" for k, v in summary.items())]
    table = "\n".join(lines) + "\n"
    (Path(workspace) / "grades.md").write_text(table)
    return {**summary, "table": table}
