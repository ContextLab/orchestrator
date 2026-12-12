"""Helpers for the built-in ``draft`` pipeline, which turns an outline into a pipeline, and the
``tool`` pipeline, which turns a description into a saved tool.

The pipelines themselves are ``pipelines/draft.yaml`` and ``pipelines/tool.yaml`` next to this file;
``orchestrator draft`` and ``orchestrator tool new`` run them. These functions are their code steps
and checks: they split the outline into numbered items, make sure the plan covers every item,
validate the YAML that the author writes, check a tool's interface, and run the written tests.
"""

from __future__ import annotations

import ast
import keyword
import os
import re
import subprocess
import sys
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from ._lazy import lazy_import
from .tools import BUILTIN_TOOLS, CODE_TOOLS
from .tools.core import tool_signature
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
    validating runs none of the drafted code. A step that names a saved tool by its bare name does
    import that tool's file from ``~/.config/orchestrator/tools`` (code saved there earlier, which may
    itself have been written by a model with ``orchestrator tool new``)."""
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
    return _module_passes_tests("helpers", helpers, tests, run, model, {"pipeline.yaml": output["yaml"]})


def tool_passes_tests(output: dict[str, Any], name: str, run: bool = True, model: str = "") -> list[str]:
    """Check: as :func:`helpers_pass_tests`, for a tool written as ``<name>.py`` (``output['code']``)
    with its tests in ``test_<name>.py`` (``output['tests']``)."""
    if not output["code"].strip():
        return [f"{name}.py is empty"]
    return _module_passes_tests(name, output["code"].strip(), output["tests"].strip(), run, model,
                                tool=name)


def _module_passes_tests(module: str, code: str, tests: str, run: bool, model: str,
                         extra_files: dict[str, str] | None = None, tool: str = "") -> list[str]:
    """Syntax, a test calling every public function of ``<module>.py``, and (if ``run``) the tests in
    ``test_<module>.py`` passing in a throwaway home folder, beside ``extra_files``; with ``tool``,
    first that the function of that name can be wrapped as a tool (its parameter types are ones tools
    take). Running them needs pytest (the ``build`` extra, installed on demand), else a ToolError says
    how to install it."""
    found = []
    for name, source in ((f"{module}.py", code), (f"test_{module}.py", tests)):
        try:
            ast.parse(source)
        except SyntaxError as exc:
            found.append(f"{name} line {exc.lineno}: {exc.msg}")
    if found:
        return found
    untested = [f for f in _public_functions(code) if not re.search(rf"\b{f}\(", tests)]
    if untested:
        return [f"no test calls {', '.join(untested)} in test_{module}.py"]
    if not run:
        return []
    lazy_import("pytest", "build", "running drafted tests")  # written tests may use pytest.raises
    with tempfile.TemporaryDirectory() as tmp:
        files = {**(extra_files or {}), f"{module}.py": code, f"test_{module}.py": tests}
        for name, text in files.items():
            (Path(tmp) / name).write_text(text)
        try:
            proc = subprocess.run([sys.executable, "-c", _RUN_TESTS, f"test_{module}", tool], cwd=tmp,
                                  capture_output=True, text=True, timeout=600, env=_test_env(tmp, model))
        except subprocess.TimeoutExpired:
            return [f"the tests in test_{module}.py did not finish within 10 minutes"]
    if proc.returncode == _NOT_A_TOOL:
        return [f"{module}.py cannot be used as a tool: {proc.stdout.strip()[-1000:]}"]
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr).strip()[-3000:]
        return [f"the tests in test_{module}.py failed:\n{tail}"]
    return []


_NOT_A_TOOL = 3  # the exit code of _RUN_TESTS when the tool's function cannot be wrapped as a tool
_RUN_TESTS = """
import importlib, sys, traceback
sys.path.insert(0, '.')
if sys.argv[2]:  # the tool's function must be one pipelines can load (the same wrapping they use)
    from orchestrator.tools.core import tool_from_function
    try:
        tool_from_function(sys.argv[2], getattr(importlib.import_module(sys.argv[2]), sys.argv[2]))
    except TypeError as exc:
        print(exc)
        sys.exit(3)
module = importlib.import_module(sys.argv[1])
tests = [(n, f) for n, f in vars(module).items() if n.startswith('test_') and callable(f)]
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
    print(sys.argv[1] + '.py defines no test_ functions')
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
    """The pipeline syntax reference, for agents that write pipelines, ending with one line per
    built-in tool: its signature (``opt?: type = default`` for a parameter that may be left out), its
    result fields and its first sentence, ``[code]`` marking tools that run code.

    Installed packages carry the syntax as ``orchestrator/reference.md``; a source checkout reads
    ``docs/pipelines.md``.
    """
    packaged = resources.files("orchestrator").joinpath("reference.md")
    syntax = (packaged.read_text() if packaged.is_file()
              else (Path(__file__).resolve().parents[2] / "docs" / "pipelines.md").read_text())
    lines = (tool_signature(BUILTIN_TOOLS[name], name in CODE_TOOLS) for name in sorted(BUILTIN_TOOLS))
    legend = ("One line per built-in tool: `name(param: type, opt?: type = default) -> {result fields}` "
              "and its first sentence. `opt?:` marks a parameter that may be left out (it then takes the "
              "default); `[code]` marks a code tool, which a pipeline made during a run may not use.\n\n")
    return f"{syntax}\n## Tool signatures\n\n{legend}```text\n" + "\n".join(lines) + "\n```\n"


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


def code_rules() -> str:
    """The rules for the Python that the ``draft`` and ``tool`` pipelines have a model write."""
    return """\
- Standard library first (urllib.request, json, csv, xml.etree.ElementTree, statistics, re,
  datetime ...). Type hints and a docstring on every function.
- Arguments and return values are plain JSON-like data (str, int, float, bool, list, dict).
- A function that reads or writes files takes a keyword-only `workspace: str` argument, last and
  after `*` (`def f(path: str, limit: int = 20, *, workspace: str)`); the run fills it in, and the
  function resolves relative paths inside it. Tests pass it by keyword: `f("a.txt", workspace=tmp)`.
- Raise an exception with a clear message on failure (network error, bad response, nothing parsed
  from a non-empty response); never return an empty or partial result as if it were complete. Web
  requests set a User-Agent and a timeout, and retry once on a transient error.
- The tests file has a test function (no arguments; use tempfile for files) for every public
  function. Tests make real calls (real network, real files), assert specific properties of the
  real results, and print what they got. No mocks.
- Functions do not call models (that is what instruction steps are for). If a test must call a
  model anyway, it reads the model name ("provider:model") from the ORCHESTRATOR_TEST_MODEL
  environment variable."""


# ------------------------------------------------------------------ the tool builder (tool.yaml)
TOOL_PIPELINE = Path(__file__).parent / "pipelines" / "tool.yaml"

_NOT_TOOL_EXTRAS = {"all", "build", "dev", "docs", "examples"}  # extras that hold no tool libraries


def optional_libraries() -> str:
    """Orchestrator's optional extras and the module names to import from each, one ``extra: name,
    name`` line per extra, for a tool writer that must import them with ``lazy_import(name, extra,
    ...)``. The names are the ones orchestrator's own ``lazy_import`` calls use (``docx``, not the
    distribution name ``python-docx``), found by reading its source."""
    by_extra: dict[str, set[str]] = {}
    for path in Path(__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "lazy_import" and len(node.args) >= 2
                    and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in node.args[:2])):
                name, extra = node.args[0].value, node.args[1].value
                if extra not in _NOT_TOOL_EXTRAS:
                    by_extra.setdefault(extra, set()).add(name)
    return "\n".join(f"{extra}: {', '.join(sorted(names))}" for extra, names in sorted(by_extra.items()))


def tool_name_refused(name: str, folder: str | Path) -> str | None:
    """Why ``name`` cannot be a new saved tool in ``folder``, or None if it can."""
    if not name.isidentifier() or keyword.iskeyword(name):
        return f"'{name}' is not a Python identifier (use snake_case letters, digits and _)"
    if name in BUILTIN_TOOLS:
        return f"'{name}' is a built-in tool"
    if name in sys.stdlib_module_names:
        return f"'{name}' is a standard library module, which the tool file would hide"
    if (Path(folder) / f"{name}.py").exists():
        return f"{Path(folder) / f'{name}.py'} already exists"
    return None


def tool_plan_problems(output: dict[str, Any], name: str, folder: str) -> list[str]:
    """Check: the planned tool has the requested name (if one was given), and that name is free."""
    if name and output["name"] != name:
        return [f"the tool must be named '{name}', as requested (the plan says '{output['name']}')"]
    refused = tool_name_refused(output["name"], folder)
    return [f"choose another name: {refused}"] if refused else []


def tool_problems(output: dict[str, Any], name: str) -> list[str]:
    """Check: ``output['code']`` defines exactly one public function, ``name``, with typed parameters,
    a docstring and a TypedDict class from the same file as its return annotation, and imports only
    the standard library and orchestrator (other libraries go through ``lazy_import``)."""
    try:
        tree = ast.parse(output["code"])
    except SyntaxError:
        return []  # reported by tool_passes_tests
    found = []
    public = _public_functions(output["code"])
    if public != [name]:
        found.append(f"{name}.py must define exactly one public function, '{name}' (it defines: "
                     f"{', '.join(public) or 'none'}); start the names of other functions with _")
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
               and n.name == name), None)
    if fn is not None:
        args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
        untyped = [a.arg for a in args if a.annotation is None]
        if untyped:
            found.append(f"parameters without a type annotation: {', '.join(untyped)}")
        if fn.args.vararg or fn.args.kwarg:
            found.append(f"'{name}' may not take *args or **kwargs; name every parameter")
        typeddicts = {n.name for n in tree.body if isinstance(n, ast.ClassDef)
                      and any(ast.unparse(b).rpartition(".")[2] == "TypedDict" for b in n.bases)}
        if not (isinstance(fn.returns, ast.Name) and fn.returns.id in typeddicts):
            got = ast.unparse(fn.returns) if fn.returns else "no return annotation"
            found.append(f"'{name}' must be annotated to return a TypedDict class defined in {name}.py "
                         f"(class Result(TypedDict): ...), not {got}")
        if not ast.get_docstring(fn):
            found.append(f"'{name}' needs a docstring: its first line is what models see")
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.partition(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            imported.add(node.module.partition(".")[0])
    outside = sorted(imported - sys.stdlib_module_names - {"orchestrator"})
    if outside:
        found.append(f"import {', '.join(outside)} with orchestrator._lazy.lazy_import inside the "
                     "function, not an import statement")
    return found


def save_tool(name: str, code: str, tests: str, folder: str) -> dict[str, str]:
    """Write ``<folder>/<name>.py`` and ``<folder>/test_<name>.py``; return their paths."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"code": out / f"{name}.py", "tests": out / f"test_{name}.py"}
    paths["code"].write_text(code.rstrip() + "\n")
    paths["tests"].write_text(tests.rstrip() + "\n")
    return {key: str(path) for key, path in paths.items()}
