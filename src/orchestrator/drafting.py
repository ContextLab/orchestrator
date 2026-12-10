"""Helpers for the built-in ``draft`` pipeline, which turns an outline into a pipeline.

The pipeline itself is ``pipelines/draft.yaml`` next to this file; ``orchestrator draft`` runs it.
These functions are its code steps and checks: they split the outline into numbered items, make
sure the plan covers every item, and validate the YAML that the author writes.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from .validate import problems

DRAFT_PIPELINE = Path(__file__).parent / "pipelines" / "draft.yaml"

_ITEM = re.compile(r"^(?P<indent>[ \t]*)(?:\(?(?:\d+|[a-zA-Z])[.)]|[-*•+])\s+(?P<text>\S.*)$")


def outline_items(outline: str) -> list[dict[str, str]]:
    """Split an outline into items with hierarchical ids ("1", "2", "2.1", ...).

    Numbered or lettered lines (``1.``, ``1)``, ``a.``, ``(b)``) and bullets (``-``, ``*``, ``+``, ``•``)
    start items; deeper indentation
    makes a sub-item; other non-empty lines continue the previous item. Items are numbered by
    position, so "1." twice still gives "1" and "2". If there are no list markers at all, each
    non-empty line is an item.
    """
    items: list[dict[str, Any]] = []
    stack: list[tuple[int, dict[str, Any]]] = []  # (indent, item) for the current path
    for line in outline.splitlines():
        match = _ITEM.match(line)
        if not match:
            if line.strip() and items:
                items[-1]["text"] += " " + line.strip()
            continue
        indent = len(match["indent"].expandtabs(4))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1] if stack else None
        siblings = parent["children"] if parent else [i for i in items if "." not in i["id"]]
        prefix = f"{parent['id']}." if parent else ""
        item = {"id": f"{prefix}{len(siblings) + 1}", "text": match["text"].strip(), "children": []}
        if parent:
            parent["children"].append(item)
        items.append(item)
        stack.append((indent, item))
    if not items:
        lines = [line.strip() for line in outline.splitlines() if line.strip()]
        return [{"id": str(i + 1), "text": text} for i, text in enumerate(lines)]
    return [{"id": i["id"], "text": i["text"]} for i in items]


def plan_covers_outline(output: dict[str, Any], items: list[dict[str, str]]) -> list[str]:
    """Check: every outline item is covered by some planned step, and no step cites an item that
    does not exist. A parent item counts as covered when all of its sub-items are."""
    ids = {item["id"] for item in items}
    covered: set[str] = set()
    found = []
    for step in output["steps"]:
        for ref in step["covers"]:
            if ref not in ids:
                found.append(f"step '{step['id']}' covers '{ref}', which is not an outline item "
                             f"(items: {', '.join(sorted(ids, key=_item_key))})")
            covered.add(ref)
    for item in items:
        children = [i for i in ids if i.startswith(item["id"] + ".")]
        if item["id"] not in covered and not (children and all(c in covered for c in children)):
            found.append(f"outline item {item['id']} ({item['text']!r}) is not covered by any step")
    return found


def yaml_problems(output: dict[str, Any]) -> list[str]:
    """Check: the pipeline YAML in ``output['yaml']`` is valid (an empty list means it is). Its
    function steps may only name functions in the drafted helpers.py. The validator imports what
    function steps name, so it sees a stub of helpers.py (the same function names, empty bodies):
    validating never runs model-written code."""
    helpers = output.get("helpers", "")
    try:
        stub = _stub(helpers)
    except SyntaxError as exc:
        return [f"helpers.py line {exc.lineno}: {exc.msg}"]
    try:
        data = yaml.safe_load(output["yaml"])
    except yaml.YAMLError:
        data = None  # the validator reports it, without importing anything
    outside = [r for r in _refs(data, "function") if not _HELPER_REF.fullmatch(r)]
    if outside:
        return ["function steps, checks and custom tools may only name helpers.py:<function>, not "
                + ", ".join(outside)]
    away = [r for r in _refs(data, "pipeline") if not r.startswith(("$", "="))
            and (Path(r).is_absolute() or r.startswith("~") or ".." in Path(r).parts)]
    if away:
        return ["pipeline steps may only name files beside the drafted pipeline, not " + ", ".join(away)]
    with tempfile.TemporaryDirectory() as tmp:
        _stage({"yaml": output["yaml"], "helpers": stub}, Path(tmp))
        return problems(output["yaml"], base_dir=Path(tmp))


def helpers_pass_tests(output: dict[str, Any], run: bool = True, model: str = "") -> list[str]:
    """Check: every public function in helpers.py has a test in test_helpers.py, and (unless ``run``
    is false) every test passes. The tests make real calls, so this runs the drafted code here.
    ``model`` is offered to tests that must call a model (as ORCHESTRATOR_TEST_MODEL)."""
    helpers, tests = output.get("helpers", "").strip(), output.get("tests", "").strip()
    if not helpers:
        return ["test_helpers.py was written but helpers.py is empty"] if tests else []
    found = []
    for name, source in (("helpers.py", helpers), ("test_helpers.py", tests)):
        try:
            ast.parse(source)
        except SyntaxError as exc:
            found.append(f"{name} line {exc.lineno}: {exc.msg}")
    if found:
        return found
    untested = [f for f in _public_functions(helpers) if not re.search(rf"\b{f}\(", tests)]
    if untested:
        return [f"no test calls {', '.join(untested)} in test_helpers.py"]
    if not run:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        _stage(output, Path(tmp))
        try:
            proc = subprocess.run([sys.executable, "-c", _RUN_TESTS], cwd=tmp, capture_output=True,
                                  text=True, timeout=600, env=_test_env(tmp, model))
        except subprocess.TimeoutExpired:
            return ["the helper tests did not finish within 10 minutes"]
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr).strip()[-3000:]
        return [f"helper tests failed:\n{tail}"]
    return []


_RUN_TESTS = """
import sys, traceback
sys.path.insert(0, '.')
import test_helpers
tests = [(n, f) for n, f in vars(test_helpers).items() if n.startswith('test_') and callable(f)]
failed = 0
for name, fn in tests:
    try:
        fn()
        print('passed', name)
    except Exception:
        failed += 1
        print('FAILED', name)
        traceback.print_exc(limit=4, file=sys.stdout)
if not tests:
    print('test_helpers.py defines no test_ functions')
sys.exit(1 if failed or not tests else 0)
"""


def _test_env(home: str, model: str) -> dict[str, str]:
    """The environment for drafted tests: this process's (API keys included, so a test can call a
    model), with a throwaway home folder, plus the model a test should use if it must call one."""
    xdg = {k: v for k, v in os.environ.items() if not k.startswith("XDG_")}
    return xdg | {"HOME": home, "PYTHONDONTWRITEBYTECODE": "1", "ORCHESTRATOR_TEST_MODEL": model}


def _stage(output: dict[str, Any], folder: Path) -> None:
    """Write a drafted pipeline and its helpers into ``folder``, as ``orchestrator draft`` saves them."""
    (folder / "pipeline.yaml").write_text(output["yaml"])
    for name, key in (("helpers.py", "helpers"), ("test_helpers.py", "tests")):
        if output.get(key, "").strip():
            (folder / name).write_text(output[key])


_HELPER_REF = re.compile(r"helpers\.py:[A-Za-z_][A-Za-z0-9_]*")


def _refs(data: Any, key: str) -> list[str]:
    """Every value of ``key`` at any depth of parsed pipeline YAML. For ``function``, also the
    custom tools declared under the top-level ``tools:``."""
    found: list[str] = []
    if key == "function" and isinstance(data, dict) and isinstance(data.get("tools"), dict):
        found += [str(v) for v in data["tools"].values()]

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for name, value in node.items():
                if name == key:
                    found.append(str(value))
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(data)
    return found


def _stub(source: str) -> str:
    """helpers.py with every top-level function kept by name only: nothing in it runs on import."""
    names = [n.name for n in ast.parse(source).body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    return "".join(f"def {name}(*args, **kwargs):\n    pass\n\n\n" for name in names)


def _public_functions(source: str) -> list[str]:
    return [node.name for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and not node.name.startswith("_")]


def yaml_matches_plan(output: dict[str, Any], plan: dict[str, Any]) -> list[str]:
    """Check: the pipeline has every planned step, input and output, by name."""
    try:
        data = yaml.safe_load(output["yaml"])
    except yaml.YAMLError:
        return []  # reported by yaml_problems
    if not isinstance(data, dict):
        return []
    step_ids = set(_ids(data.get("steps") or []))
    found = [f"planned step '{s['id']}' is missing from the pipeline"
             for s in plan["steps"] if s["id"] not in step_ids]
    for kind, planned in (("input", plan["inputs"]), ("output", plan["outputs"])):
        written = data.get(kind + "s") or {}
        found += [f"planned {kind} '{p['name']}' is missing from the pipeline"
                  for p in planned if p["name"] not in written]
    return found


def syntax_reference() -> str:
    """The pipeline syntax reference, for agents that write pipelines.

    Installed packages carry it as ``orchestrator/reference.md``; a source checkout reads
    ``docs/pipelines.md``.
    """
    packaged = resources.files("orchestrator").joinpath("reference.md")
    if packaged.is_file():
        return packaged.read_text()
    return (Path(__file__).resolve().parents[2] / "docs" / "pipelines.md").read_text()


def _ids(steps: list[Any]) -> list[str]:
    out = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        if "id" in step:
            out.append(str(step["id"]))
        for key in ("steps", "parallel"):
            if isinstance(step.get(key), list):
                out.extend(_ids(step[key]))
    return out


def _item_key(item_id: str) -> list[int]:
    return [int(part) for part in item_id.split(".")]
