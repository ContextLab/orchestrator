"""Development tools: Python in a throwaway venv, notebooks, pytest and ruff."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, TypedDict

from .._lazy import lazy_import
from .core import (
    MAX_OUTPUT_CHARS,
    ToolContext,
    ToolError,
    ToolSpec,
    _process_env,
    _truncate,
    run_process,
    system_program,
    tool_from_function,
)


class PythonEnvResult(TypedDict):
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool


class NotebookCell(TypedDict):
    index: int
    outputs: list[str]
    error: str | None


class RunNotebookResult(TypedDict):
    cells: list[NotebookCell]
    ok: bool


class TestFailure(TypedDict):
    test: str
    message: str


class RunTestsResult(TypedDict):
    passed: int
    failed: int
    errors: int
    skipped: int
    failures: list[TestFailure]


class LintIssue(TypedDict):
    file: str
    line: int
    code: str
    message: str


class LintResult(TypedDict):
    issues: list[LintIssue]
    truncated: bool


MAX_OUTPUT_PER_CELL_OUTPUT = 2_000  # one notebook output; all of a notebook's outputs share 20 000
MAX_FAILURES = 50
MAX_FAILURE_MESSAGE_CHARS = 1_000
MAX_LINT_ISSUES = 1_000
_RUFF_INSTALL = {"brew": "ruff", "apt": "ruff", "conda": "ruff"}

# a plain PyPI requirement: name, optional extras and version bounds (no URLs, paths, options, markers)
_VERSION = r"(?:==|>=|<=|~=|!=|<|>)\s*[A-Za-z0-9][A-Za-z0-9.*+!_-]*"
_PACKAGE = re.compile(
    rf"[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[A-Za-z0-9._,-]+\])?\s*(?:{_VERSION}(?:\s*,\s*{_VERSION})*)?\Z")


def _venv_python(venv: Path) -> Path:
    return venv / "bin" / "python"


async def _make_venv(venv: Path, packages: list[str], timeout: float) -> None:
    """Create ``venv`` with ``packages`` (uv if installed, else venv and pip); a failed build is removed."""
    uv = shutil.which("uv")
    cwd = venv.parent
    if uv:
        steps = [[uv, "venv", "--python", sys.executable, str(venv)]]
        if packages:
            steps.append([uv, "pip", "install", "--python", str(_venv_python(venv)), *packages])
    else:
        steps = [[sys.executable, "-m", "venv", str(venv)]]
        if packages:
            steps.append([str(_venv_python(venv)), "-m", "pip", "install", "--disable-pip-version-check",
                          *packages])
    try:
        for argv in steps:
            result = await run_process(argv, cwd, timeout)
            if result["timed_out"] or result["exit_code"] != 0:
                what = f"timed out after {timeout:.0f}s" if result["timed_out"] else \
                    _truncate(result["stderr"] or result["stdout"], 2_000)
                raise ToolError(f"could not install the packages {packages} ({what}): check the names and "
                                "versions, the network connection, or raise timeout")
        (venv / ".ready").touch()
    except BaseException:
        shutil.rmtree(venv, ignore_errors=True)
        raise


async def python_env(code: str, packages: list[str], timeout: float = 300, *,
                     context: ToolContext) -> PythonEnvResult:
    """Run Python source in a virtual environment with the given PyPI packages installed.

    ``packages`` are plain requirements such as ``tabulate`` or ``pandas>=2,<3`` (no URLs, file paths,
    options such as ``--index-url``, or environment markers). The environment lives in
    ``.scratch/venvs/venv-<hash of the packages>`` of the workspace and is reused by later calls with the
    same packages, so only the first call installs. ``timeout`` (seconds) limits the install and the
    code separately. Returns the same shape as run_python. Packages run as you: install only trusted ones."""
    for spec in packages:
        if not _PACKAGE.match(spec):
            raise ToolError(f"package '{spec}' is not a plain requirement: use a PyPI name with optional "
                            "extras and version bounds, such as 'pandas>=2,<3'")
    key = hashlib.sha256("\n".join(sorted({p.replace(" ", "") for p in packages})).encode()).hexdigest()[:12]
    venv = context.path(".scratch/venvs") / f"venv-{key}"
    if not (venv / ".ready").exists():
        shutil.rmtree(venv, ignore_errors=True)  # a build that was interrupted
        venv.parent.mkdir(parents=True, exist_ok=True)
        await _make_venv(venv, packages, timeout)
    env = {"VIRTUAL_ENV": str(venv), "PATH": f"{venv / 'bin'}:{_process_env()['PATH']}"}
    return await run_process([str(_venv_python(venv)), "-"], context.workspace, timeout, stdin=code,
                             env=env)


def _output_text(output: Any) -> str:
    kind = output["output_type"]
    if kind == "stream":
        return output["text"]
    if kind == "error":
        return f"{output['ename']}: {output['evalue']}"
    data = output.get("data", {})
    return data.get("text/plain") or f"[{', '.join(data) or 'no data'}]"


async def run_notebook(path: str, timeout: float = 600, *, context: ToolContext) -> RunNotebookResult:
    """Run every code cell of a Jupyter notebook (``.ipynb``) in the workspace, from the notebook's
    folder, stopping at the first cell that raises. Returns the code cells that ran as ``{index, outputs,
    error}`` (``index`` counts all cells from 0; ``outputs`` are text, each cut at 2 000 characters and
    the lot at 20 000; ``error`` is ``Name: message`` or null) and ``ok``, false if a cell raised. The
    notebook file is not changed. ``timeout`` (seconds) limits the whole run."""
    nbformat = lazy_import("nbformat", "notebooks", "reading notebooks")
    nbclient = lazy_import("nbclient", "notebooks", "running notebooks")
    lazy_import("ipykernel", "notebooks", "running notebooks")
    nb_path = context.path(path)
    if not nb_path.is_file():
        raise ToolError(f"no such file: {path}: check the path with list_files")
    try:
        notebook = nbformat.read(nb_path, as_version=4)
    except Exception as exc:  # nbformat raises several unrelated types for bad files
        raise ToolError(f"{path} is not a valid notebook ({exc}): open it in Jupyter or recreate it") from exc
    client = nbclient.NotebookClient(notebook, timeout=None, kernel_name="python3",
                                     resources={"metadata": {"path": str(nb_path.parent)}})
    failed = False
    began = time.monotonic()
    try:
        await asyncio.wait_for(client.async_execute(), timeout)
    except nbclient.exceptions.CellExecutionError:
        failed = True  # the notebook holds the outputs up to and including the failing cell
    except Exception as exc:  # nbclient reports its own cancelled kernel as "Kernel died"
        if isinstance(exc, TimeoutError) or time.monotonic() - began >= timeout:
            raise ToolError(f"the notebook timed out after {timeout:.0f}s: raise timeout or shorten the "
                            "slow cell") from exc
        raise ToolError(f"could not run {path} ({type(exc).__name__}: {exc}): check that ipykernel is "
                        "installed (pip install 'orchestrator[notebooks]')") from exc
    cells: list[NotebookCell] = []
    budget = MAX_OUTPUT_CHARS
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code" or cell.execution_count is None:
            continue
        outputs, error = [], None
        for output in cell.outputs:
            text = _output_text(output)
            if output["output_type"] == "error":
                error = text
            shown = _truncate(text, min(MAX_OUTPUT_PER_CELL_OUTPUT, max(budget, 0)))
            budget -= len(shown)
            outputs.append(shown)
        cells.append({"index": index, "outputs": outputs, "error": error})
    return {"cells": cells, "ok": not failed}


# The pytest options run_tests accepts. Anything else is refused: options can load plugins, write
# files or point pytest outside the workspace, and a denylist misses clusters (-qo) and prefixes (--log=).
ALLOWED_PYTEST_ARGS = (
    "-q -v -x -s -l (or clusters of these such as -qx, -vv); -k EXPR and -m EXPR (also -kEXPR); "
    "--maxfail N; -r CHARS; --tb auto|long|short|line|native|no; --durations N; --lf; --ff; --co; "
    "--collect-only; --sw; --stepwise; --no-header; -p no:cacheprovider; and test paths or node ids "
    "inside the workspace")
_FLAGS = {"--lf", "--ff", "--co", "--collect-only", "--sw", "--stepwise", "--no-header"}
_TB_STYLES = {"auto", "long", "short", "line", "native", "no"}
_CLUSTER = re.compile(r"-[qvxsl]+\Z")
_INTEGER = re.compile(r"[0-9]+\Z")
_LETTERS = re.compile(r"[A-Za-z]+\Z")


def _checked_args(context: ToolContext, args: list[str]) -> None:
    """Refuse any argument not on the allowlist; a test path must stay inside the workspace."""
    def refuse(arg: str) -> ToolError:
        return ToolError(f"argument '{arg}' is not allowed in args: run_tests accepts only "
                         f"{ALLOWED_PYTEST_ARGS}; remove or replace it")

    def value_ok(option: str, value: str) -> bool:
        if option in ("-k", "-m"):
            # an expression, never a path; "@file" would make pytest read more arguments from a file
            return not value.startswith(("@", "-"))
        if option in ("--maxfail", "--durations"):
            return bool(_INTEGER.match(value))
        if option == "-r":
            return bool(_LETTERS.match(value))
        if option == "--tb":
            return value in _TB_STYLES
        return option == "-p" and value == "no:cacheprovider"

    i = 0
    while i < len(args):
        arg = args[i]
        i += 1
        if arg in _FLAGS or _CLUSTER.match(arg):
            continue
        if arg.startswith("@"):  # pytest reads more arguments from the named file, past this check
            raise refuse(arg)
        if not arg.startswith("-"):
            context.path(arg.split("::")[0])  # raises "outside the workspace"
            continue
        if arg in ("-k", "-m", "--maxfail", "--durations", "-r", "--tb", "-p"):  # value is the next argument
            if i >= len(args) or not value_ok(arg, args[i]):
                raise refuse(arg if i >= len(args) else f"{arg} {args[i]}")
            i += 1
        elif arg[:2] in ("-k", "-m", "-r", "-p") and value_ok(arg[:2], arg[2:]):
            continue
        elif arg.partition("=")[0] in ("--maxfail", "--durations", "--tb") and "=" in arg \
                and value_ok(*arg.split("=", 1)):
            continue
        else:
            raise refuse(arg)


def _workspace_pytest_config(root: Path) -> Path | None:
    """The pytest configuration file in the workspace folder itself (not above it), if it has one."""
    for name, marker in (("pytest.ini", ""), (".pytest.ini", ""), ("pyproject.toml", "[tool.pytest"),
                         ("tox.ini", "[pytest]"), ("setup.cfg", "[tool:pytest]")):
        path = root / name
        if path.is_file() and marker in path.read_text(errors="replace"):
            return path
    return None


def _junit_results(xml_path: Path) -> RunTestsResult:
    suite = ET.parse(xml_path).getroot()
    result: RunTestsResult = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "failures": []}
    for case in suite.iter("testcase"):
        name = f"{case.get('classname', '').replace('.', '/')}.py::{case.get('name')}" \
            if case.get("classname") else str(case.get("name"))
        problem = next((c for c in case if c.tag in ("failure", "error")), None)
        if problem is None:
            result["skipped" if case.find("skipped") is not None else "passed"] += 1
            continue
        result["failed" if problem.tag == "failure" else "errors"] += 1
        if len(result["failures"]) < MAX_FAILURES:
            message = (problem.text or problem.get("message") or "").strip()
            result["failures"].append({"test": name, "message": _truncate(message,
                                                                          MAX_FAILURE_MESSAGE_CHARS)})
    return result


async def run_tests(path: str = ".", args: list[str] | None = None, *,
                    context: ToolContext) -> RunTestsResult:
    """Run pytest on a file or folder of the workspace and return the counts and what failed.

    Returns ``{passed, failed, errors, skipped, failures: [{test, message}]}``; ``errors`` includes
    collection errors and fixture errors, and ``failures`` lists the failed and errored tests (at most
    50, messages cut at 1 000 characters). ``args`` are extra pytest options from a fixed list:
    ``-q -v -x -s -l`` (and clusters such as ``-qx``), ``-k EXPR``, ``-m EXPR``, ``--maxfail N``,
    ``-r CHARS``, ``--tb STYLE``,
    ``--durations N``, ``--lf``, ``--ff``, ``--co``, ``--collect-only``, ``--sw``, ``--stepwise``,
    ``--no-header`` and ``-p no:cacheprovider``; anything else is refused, and the remaining arguments
    are test paths or node ids that must stay inside the workspace.
    The tests run as you, for at most 5 minutes (the fixed limit for one call)."""
    lazy_import("pytest", "build", "running tests")
    args = args or []
    target = context.path(path)
    if not target.exists():
        raise ToolError(f"no such file or folder: {path}: check the path with list_files")
    _checked_args(context, args)
    root = context.workspace.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = Path(tmp) / "junit.xml"
        config = _workspace_pytest_config(root)
        if config is None:  # none in the workspace: an empty one, so none above it is found
            config = Path(tmp) / "pytest.ini"
            config.write_text("[pytest]\n")
        # pinned by the tool (not subject to the allowlist): the rootdir and config file are the
        # workspace's, never ones found above it; the config's addopts could smuggle in refused
        # options, so it is emptied; the cache stays in the workspace
        pinned = [f"--rootdir={root}", "-c", str(config), "-o", "addopts=",
                  "-o", f"cache_dir={root / '.pytest_cache'}"]
        result = await run_process(
            [sys.executable, "-m", "pytest", f"--junitxml={xml_path}", *pinned, *args,
             str(target)], context.workspace, context.shell_timeout, env={"PYTEST_ADDOPTS": ""})
        if result["timed_out"]:
            raise ToolError(f"pytest timed out after {context.shell_timeout:.0f}s: run fewer tests with "
                            "path or args such as ['-k', 'name']")
        # exit 0 passed, 1 failed, 2 interrupted (collection errors: in the XML), 5 nothing collected;
        # 3 (internal error) and 4 (usage error) write an empty file that is not an answer
        if not xml_path.exists() or result["exit_code"] not in (0, 1, 2, 5):
            detail = _truncate((result["stderr"] + result["stdout"]).strip(), 2_000)
            raise ToolError(f"pytest produced no results (exit code {result['exit_code']}): {detail}: "
                            "fix the arguments or the test setup")
        return _junit_results(xml_path)


def _ruff() -> str:
    beside_python = Path(sys.executable).parent / "ruff"
    if beside_python.exists():
        return str(beside_python)
    return system_program("ruff", **_RUFF_INSTALL)


async def lint(path: str = ".", *, context: ToolContext) -> LintResult:
    """Check Python files in the workspace with ruff (using the project's ruff configuration if any).

    Returns ``{issues: [{file, line, code, message}], truncated}``; ``file`` is relative to the
    workspace, ``code`` is the rule (for example ``F401``) and a file that does not parse gives one
    issue with the code ``syntax-error``. At most 1 000 issues come back. Needs ruff."""
    ruff = _ruff()
    target = context.path(path)
    if not target.exists():
        raise ToolError(f"no such file or folder: {path}: check the path with list_files")
    result = await run_process([ruff, "check", "--output-format", "json", "--no-cache",
                                "--extend-exclude", ".scratch", str(target)], context.workspace,
                               context.shell_timeout)
    if result["timed_out"]:
        raise ToolError(f"ruff timed out after {context.shell_timeout:.0f}s: lint a smaller path")
    try:
        if result["exit_code"] not in (0, 1):
            raise ValueError(result["stderr"])
        found = json.loads(result["stdout"] or "[]")
    except ValueError as exc:
        raise ToolError(f"ruff failed ({_truncate(str(exc) or result['stdout'], 2_000)}): "
                        "fix the ruff configuration or the path") from exc
    root = context.workspace.resolve()
    issues: list[LintIssue] = []
    for item in found[:MAX_LINT_ISSUES]:
        file = Path(item["filename"]).resolve()
        issues.append({"file": str(file.relative_to(root)) if root in file.parents else str(file),
                       "line": item["location"]["row"], "code": item["code"] or "syntax-error",
                       "message": item["message"]})
    return {"issues": issues, "truncated": len(found) > MAX_LINT_ISSUES}


TOOLS: list[ToolSpec] = [
    tool_from_function(fn.__name__, fn) for fn in (python_env, run_notebook, run_tests, lint)
]
CODE: set[str] = {"python_env", "run_notebook", "run_tests", "lint"}  # run Python, a kernel, pytest, ruff


# what the tools need: optional libraries (the extras of pyproject.toml, imported with lazy_import)
# and programs that must be installed (found with system_program); tests/test_docs.py checks them
EXTRAS: dict[str, tuple[str, ...]] = {
    "run_notebook": ("notebooks",),
    "run_tests": ("build",),
}
PROGRAMS: dict[str, tuple[str, ...]] = {
    "lint": ("ruff",),
}
