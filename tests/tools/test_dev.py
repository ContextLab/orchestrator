"""Dev tools: real venvs, notebooks, pytest and ruff runs in a temporary workspace."""

import asyncio
import json
import shutil
import sys
from pathlib import Path

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError


def call(ctx: ToolContext, name: str, **args):
    return asyncio.run(BUILTIN_TOOLS[name].fn(ctx, **args))


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "ws").mkdir()
    return ToolContext(tmp_path / "ws")


def test_registered_and_all_are_code_tools():
    names = {"python_env", "run_notebook", "run_tests", "lint"}
    assert names <= set(BUILTIN_TOOLS)
    assert names <= CODE_TOOLS


# --------------------------------------------------------------------------- python_env
def test_python_env_without_packages_runs_in_its_own_venv(ctx):
    out = call(ctx, "python_env", code="import sys; print(sys.prefix)", packages=[])
    assert out["exit_code"] == 0 and not out["timed_out"], out
    venv = out["stdout"].strip()
    assert venv.startswith(str((ctx.workspace / ".scratch" / "venvs").resolve())), venv
    assert "venv-" in venv


def test_python_env_reuses_the_venv_per_package_set(ctx):
    code = "import sys; print(sys.prefix)"
    one = call(ctx, "python_env", code=code, packages=[])["stdout"]
    two = call(ctx, "python_env", code=code, packages=[])["stdout"]
    assert one == two
    assert len(list((ctx.workspace / ".scratch" / "venvs").glob("venv-*"))) == 1


def test_python_env_reports_failure_and_timeout(ctx):
    failed = call(ctx, "python_env", code="raise SystemExit(4)", packages=[])
    assert failed["exit_code"] == 4
    slow = call(ctx, "python_env", code="import time; time.sleep(30)", packages=[], timeout=1)
    assert slow["timed_out"] is True


@pytest.mark.parametrize("spec", ["--index-url=http://evil.example", "-e .", "./local", "/abs/path",
                                  "https://example.com/p.whl", "pkg @ https://example.com/p.whl",
                                  "pkg; python_version<'3'", "", "a b"])
def test_python_env_refuses_unsafe_package_specs(ctx, spec):
    with pytest.raises(ToolError, match="package"):
        call(ctx, "python_env", code="pass", packages=[spec])
    assert not (ctx.workspace / ".scratch").exists(), "nothing may be created for a refused spec"


@pytest.mark.network
def test_python_env_installs_a_package_from_pypi(ctx):
    out = call(ctx, "python_env", packages=["tabulate"],
               code="import tabulate; print(tabulate.tabulate([[1, 2]]))")
    assert out["exit_code"] == 0, out
    assert "1" in out["stdout"]


def test_python_env_unknown_package_is_a_tool_error(ctx):
    with pytest.raises(ToolError, match="install"):
        call(ctx, "python_env", code="pass", packages=["no-such-package-orchestrator-xyz==9.9.9"],
             timeout=120)
    assert not list((ctx.workspace / ".scratch" / "venvs").glob("venv-*")), "a failed venv is removed"


# --------------------------------------------------------------------------- run_notebook
def write_notebook(ctx, name, sources):
    hint = "{} is not installed: pip install 'orchestrator[notebooks]'"
    nbformat = pytest.importorskip("nbformat", reason=hint.format("nbformat"))
    pytest.importorskip("nbclient", reason=hint.format("nbclient"))
    pytest.importorskip("ipykernel", reason=hint.format("ipykernel"))
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(s) for s in sources]
    nbformat.write(nb, ctx.workspace / name)


def test_run_notebook_ok(ctx):
    write_notebook(ctx, "ok.ipynb", ["x = 6 * 7\nprint('hi')", "x"])
    out = call(ctx, "run_notebook", path="ok.ipynb")
    assert out["ok"] is True
    assert [c["index"] for c in out["cells"]] == [0, 1]
    assert out["cells"][0]["outputs"] == ["hi\n"] and out["cells"][0]["error"] is None
    assert out["cells"][1]["outputs"] == ["42"]


def test_run_notebook_error_in_cell_2(ctx):
    write_notebook(ctx, "bad.ipynb", ["a = 1", "b = 2", "raise ValueError('boom')", "print('never')"])
    out = call(ctx, "run_notebook", path="bad.ipynb")
    assert out["ok"] is False
    by_index = {c["index"]: c for c in out["cells"]}
    assert by_index[2]["error"] == "ValueError: boom"
    assert by_index[0]["error"] is None and by_index[1]["error"] is None
    assert 3 not in by_index or by_index[3]["outputs"] == [], "cells after the error do not run"


def test_run_notebook_runs_in_the_notebooks_folder(ctx):
    (ctx.workspace / "sub").mkdir()
    (ctx.workspace / "sub" / "data.txt").write_text("found")
    write_notebook(ctx, "sub/nb.ipynb", ["print(open('data.txt').read())"])
    assert call(ctx, "run_notebook", path="sub/nb.ipynb")["cells"][0]["outputs"] == ["found\n"]


def test_run_notebook_timeout_is_a_tool_error_and_stops_the_kernel(ctx):
    write_notebook(ctx, "slow.ipynb", ["import time; time.sleep(60)"])
    with pytest.raises(ToolError, match="timed out.*timeout"):
        call(ctx, "run_notebook", path="slow.ipynb", timeout=3)


def test_run_notebook_errors(ctx):
    with pytest.raises(ToolError, match="no such file"):
        call(ctx, "run_notebook", path="missing.ipynb")
    (ctx.workspace / "broken.ipynb").write_text("not json")
    pytest.importorskip("nbformat", reason="nbformat is not installed: pip install 'orchestrator[notebooks]'")
    with pytest.raises(ToolError, match="not a valid notebook"):
        call(ctx, "run_notebook", path="broken.ipynb")
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "run_notebook", path="../x.ipynb")


# --------------------------------------------------------------------------- run_tests
def write_tests(ctx):
    (ctx.workspace / "test_sample.py").write_text(
        "import pytest\n\n"
        "def test_ok():\n    assert 1 + 1 == 2\n\n"
        "def test_bad():\n    assert 1 + 1 == 3, 'math is broken'\n\n"
        "@pytest.mark.skip(reason='later')\ndef test_skipped():\n    pass\n\n"
        "@pytest.fixture\ndef broken():\n    raise RuntimeError('fixture failed')\n\n"
        "def test_error(broken):\n    pass\n")


def test_run_tests_counts_and_failures(ctx):
    pytest.importorskip("pytest")
    write_tests(ctx)
    out = call(ctx, "run_tests")
    print(json.dumps(out, indent=1))
    assert (out["passed"], out["failed"], out["errors"], out["skipped"]) == (1, 1, 1, 1)
    by_test = {f["test"]: f["message"] for f in out["failures"]}
    assert "math is broken" in by_test["test_sample.py::test_bad"]
    assert "fixture failed" in by_test["test_sample.py::test_error"]


def test_run_tests_on_a_file_and_with_args(ctx):
    write_tests(ctx)
    out = call(ctx, "run_tests", path="test_sample.py", args=["-k", "test_ok"])
    assert (out["passed"], out["failed"], out["errors"], out["skipped"]) == (1, 0, 0, 0)
    assert out["failures"] == []


def test_run_tests_no_tests_is_all_zero(ctx):
    (ctx.workspace / "empty.py").write_text("x = 1\n")
    out = call(ctx, "run_tests")
    assert (out["passed"], out["failed"], out["errors"], out["skipped"], out["failures"]) == (0, 0, 0, 0, [])


def test_run_tests_collection_error_counts_as_error(ctx):
    (ctx.workspace / "test_imp.py").write_text("import no_such_module_xyz\n\ndef test_a():\n    pass\n")
    out = call(ctx, "run_tests")
    assert out["errors"] == 1 and "no_such_module_xyz" in out["failures"][0]["message"]


def test_run_tests_refuses_bad_args_and_paths(ctx):
    with pytest.raises(ToolError, match="junitxml"):
        call(ctx, "run_tests", args=["--junitxml=x.xml"])
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "run_tests", path="..")
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "run_tests", args=["/etc"])
    with pytest.raises(ToolError, match="no such"):
        call(ctx, "run_tests", path="nothing_here")


def test_run_tests_args_cannot_leave_the_workspace_or_load_anything(ctx, tmp_path):
    write_tests(ctx)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("precious")
    (outside / "pytest.ini").write_text("[pytest]\n")
    ini = str(outside / "pytest.ini")
    refused = [
        # paths outside the workspace
        [".."], ["../outside"], ["test_sample.py::test_ok", str(outside)],
        # path-taking options, in every spelling
        ["--rootdir=.."], ["--rootdir", ".."], [f"--basetemp={outside}"], ["--basetemp", str(outside)],
        ["-c", ini], [f"-c{ini}"], ["--config-file", ini], ["--confcutdir=.."], ["--cache-dir", str(outside)],
        ["--import-mode=importlib"], ["--junitxml", "x.xml"], ["--ignore=.."], ["--ignore", ".."],
        # clusters, prefixes and code-loading or file-writing options
        ["-qo", "cache_dir=x"], ["-qo", f"cache_dir={outside}"], ["-o", f"cache_dir={outside}"], ["-qpos"],
        ["-p", "os"], ["-pos"], ["-qc/x"], ["-xo"], ["--log=/x"], ["--junit=/x/y"], ["--debug"],
        ["--debug=/x/y"], ["--pdbcls=os:x"], ["--override-ini=cache_dir=x"], ["--"],
        # allowed options with values they must not take
        ["--maxfail", "x"], ["--maxfail=x"], ["--tb", "../x"], ["--tb=bogus"], ["-r", "../x"],
        ["--durations", "-1"], ["-k"], ["--maxfail"],
    ]
    for args in refused:
        with pytest.raises(ToolError, match="outside the workspace|not allowed in args"):
            call(ctx, "run_tests", args=args)
    assert {p.name for p in outside.iterdir()} == {"keep.txt", "pytest.ini"}
    assert (outside / "keep.txt").read_text() == "precious", "the folder outside must survive"
    assert not (ctx.workspace / "x").exists() and not (ctx.workspace / "cache_dir=x").exists()


def test_run_tests_refusal_lists_what_is_allowed(ctx):
    with pytest.raises(ToolError, match=r"run_tests accepts only .*--maxfail N.*--tb auto"):
        call(ctx, "run_tests", args=["--debug"])


COLLECT_ONLY = (["--co"], ["--collect-only"])


@pytest.mark.parametrize("args", [
    ["-q"], ["-qx"], ["-vv"], ["-x", "-s", "-l"], ["-k", "test_one or test_two and not nothing"],
    ["-ktest_one"], ["-m", "not slow"], ["--maxfail=1"], ["--maxfail", "5"], ["--tb", "short"],
    ["--tb=no"], ["-rA"], ["-r", "fE"], ["--durations", "3"], ["--durations=0"], ["--no-header"],
    ["-p", "no:cacheprovider"], ["--co"], ["--collect-only"], ["--lf"], ["--ff"], ["--sw"],
    ["test_one.py::test_one"], ["-k", "test_one", "test_one.py"],
])
def test_run_tests_allows_the_listed_options(ctx, args):
    (ctx.workspace / "test_one.py").write_text("def test_one():\n    assert True\n")
    out = call(ctx, "run_tests", args=args)
    print(args, "->", out)
    if args not in COLLECT_ONLY:  # collection only runs nothing
        assert (out["passed"], out["failed"], out["errors"]) == (1, 0, 0)



def test_run_tests_bad_option_is_a_tool_error(ctx):
    write_tests(ctx)
    with pytest.raises(ToolError, match="pytest"):
        call(ctx, "run_tests", args=["no_such_test_file.py"])


def test_run_tests_timeout_is_a_tool_error(ctx):
    (ctx.workspace / "test_slow.py").write_text("import time\n\ndef test_slow():\n    time.sleep(30)\n")
    ctx.shell_timeout = 3
    with pytest.raises(ToolError, match="timed out"):
        call(ctx, "run_tests")


# --------------------------------------------------------------------------- lint
def ruff_available():
    if shutil.which("ruff") is None and not (Path(sys.executable).parent / "ruff").exists():
        pytest.skip("ruff is not installed: brew install ruff")


def test_lint_reports_issues_with_relative_paths(ctx):
    ruff_available()
    (ctx.workspace / "pkg").mkdir()
    (ctx.workspace / "pkg" / "m.py").write_text("import os\n\nx = 1\n")
    out = call(ctx, "lint")
    assert out["truncated"] is False
    assert out["issues"] == [{"file": "pkg/m.py", "line": 1, "code": "F401",
                              "message": "`os` imported but unused"}], out


def test_lint_clean_file_is_empty_and_path_confined(ctx):
    ruff_available()
    (ctx.workspace / "ok.py").write_text("x = 1\n")
    assert call(ctx, "lint", path="ok.py") == {"issues": [], "truncated": False}
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "lint", path="..")
    with pytest.raises(ToolError, match="no such"):
        call(ctx, "lint", path="nothing_here")


def test_lint_syntax_error_is_reported(ctx):
    ruff_available()
    (ctx.workspace / "bad.py").write_text("def f(:\n")
    out = call(ctx, "lint")
    assert out["issues"] and out["issues"][0]["file"] == "bad.py"


def test_lint_skips_scratch(ctx):
    ruff_available()
    (ctx.workspace / ".scratch" / "run").mkdir(parents=True)
    (ctx.workspace / ".scratch" / "run" / "junk.py").write_text("import os\n")
    assert call(ctx, "lint")["issues"] == []


def test_lint_without_ruff_names_install_commands(ctx, monkeypatch):
    # an empty PATH and a python whose folder has no ruff: the program really is missing
    fake = ctx.workspace / "bin"
    fake.mkdir()
    monkeypatch.setenv("PATH", str(fake))
    monkeypatch.setattr(sys, "executable", str(fake / "python"))
    with pytest.raises(ToolError, match="brew install.*apt-get install.*conda install"):
        call(ctx, "lint")



# --------------------------------------------------------------------------- run_tests: pinned config
def outside_dir(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("precious")
    return outside


def test_pytest_really_expands_at_files(tmp_path):
    """Evidence for the refusal: the installed pytest reads options from an @file."""
    import subprocess
    work = tmp_path / "w"
    work.mkdir()
    (work / "test_a.py").write_text("def test_a(tmp_path):\n    pass\n")
    (work / "args.txt").write_text(f"--basetemp={tmp_path / 'bt'}\n")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "@args.txt"], cwd=work, capture_output=True,
                   check=True)
    assert (tmp_path / "bt").is_dir(), "pytest did not expand @args.txt"


def test_run_tests_refuses_at_files_and_dashed_expressions(ctx, tmp_path):
    write_tests(ctx)
    outside = outside_dir(tmp_path)
    (ctx.workspace / "args.txt").write_text(f"--basetemp={outside}\n")
    for args in (["@args.txt"], ["@x"], ["-k", "@x"], ["-k@x"], ["-m", "@args.txt"], ["-k", "-pfoo"],
                 ["-k", "-o"], ["-m", "-c"]):
        with pytest.raises(ToolError, match="not allowed in args"):
            call(ctx, "run_tests", args=args)
    assert (outside / "keep.txt").read_text() == "precious"


def test_a_config_above_the_workspace_has_no_effect(ctx, tmp_path):
    outside = outside_dir(tmp_path)
    # the workspace's parent folder
    (tmp_path / "pytest.ini").write_text(f"[pytest]\naddopts = --basetemp={outside}\n")
    (ctx.workspace / "test_one.py").write_text("def test_one(tmp_path):\n    pass\n")
    out = call(ctx, "run_tests")
    assert (out["passed"], out["failed"], out["errors"]) == (1, 0, 0)
    assert (outside / "keep.txt").read_text() == "precious", "the parent's addopts was applied"
    assert not (tmp_path / ".pytest_cache").exists(), "the cache escaped the workspace"
    assert (ctx.workspace / ".pytest_cache").is_dir()


@pytest.mark.parametrize("name, text", [
    ("pytest.ini", "[pytest]\naddopts = --basetemp={outside}\npython_files = chk_*.py\n"),
    ("tox.ini", "[pytest]\naddopts = --basetemp={outside}\npython_files = chk_*.py\n"),
    ("setup.cfg", "[tool:pytest]\naddopts = --basetemp={outside}\npython_files = chk_*.py\n"),
    ("pyproject.toml", "[tool.pytest.ini_options]\naddopts = '--basetemp={outside}'\n"
                       "python_files = 'chk_*.py'\n"),
])
def test_workspace_config_is_used_but_its_addopts_are_not(ctx, tmp_path, name, text):
    outside = outside_dir(tmp_path)
    (ctx.workspace / name).write_text(text.format(outside=outside))
    (ctx.workspace / "chk_a.py").write_text("def test_a(tmp_path):\n    pass\n")  # found via python_files
    out = call(ctx, "run_tests")
    assert (out["passed"], out["failed"], out["errors"]) == (1, 0, 0), "the workspace config is not used"
    assert (outside / "keep.txt").read_text() == "precious", "addopts from the workspace config ran"


def test_last_failed_works_across_two_calls(ctx):
    (ctx.workspace / "test_pair.py").write_text(
        "def test_good():\n    pass\n\ndef test_bad():\n    assert False\n")
    first = call(ctx, "run_tests")
    assert (first["passed"], first["failed"]) == (1, 1)
    second = call(ctx, "run_tests", args=["--lf"])
    assert (second["passed"], second["failed"]) == (0, 1), second
