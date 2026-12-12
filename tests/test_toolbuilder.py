"""The tool builder: ``orchestrator tool new`` (pipelines/tool.yaml) and ``orchestrator tool list``."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from orchestrator import load_pipeline, run
from orchestrator.cli import main
from orchestrator.drafting import (
    DRAFT_PIPELINE,
    TOOL_PIPELINE,
    code_rules,
    optional_libraries,
    save_tool,
    tool_name_refused,
    tool_passes_tests,
    tool_plan_problems,
    tool_problems,
)
from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS
from orchestrator.validate import validate

CODE = '''
from pathlib import Path
from typing import TypedDict


class WordCount(TypedDict):
    path: str
    words: int


def word_count(path: str, encoding: str = "utf-8", *, workspace: str) -> WordCount:
    """Count the whitespace-separated words in a text file in the workspace."""
    file = Path(workspace, path).resolve()
    if not file.is_relative_to(Path(workspace).resolve()):
        raise ValueError(f"{path} is outside the workspace")
    return {"path": path, "words": len(_read(file, encoding).split())}


def _read(file: Path, encoding: str) -> str:
    return file.read_text(encoding=encoding)
'''

TESTS = '''
import tempfile
from pathlib import Path

import pytest

from word_count import word_count


def test_counts_words():
    with tempfile.TemporaryDirectory() as ws:
        Path(ws, "a.txt").write_text("one two\\nthree")
        got = word_count("a.txt", workspace=ws)
        print(got)
        assert got == {"path": "a.txt", "words": 3}


def test_refuses_paths_outside():
    with tempfile.TemporaryDirectory() as ws:
        with pytest.raises(ValueError):
            word_count("../x.txt", workspace=ws)
'''


def test_tool_pipeline_is_valid_and_shares_the_code_rules_with_draft():
    for path in (TOOL_PIPELINE, DRAFT_PIPELINE):
        pipeline = load_pipeline(path)
        validate(pipeline)
        rules = [s for s in pipeline.steps if s.id == "rules"]
        print(path.name, [s.id for s in pipeline.steps])
        assert len(rules) == 1 and rules[0].function == "orchestrator.drafting:code_rules"
    assert "No mocks." in code_rules() and "User-Agent" in code_rules() and "workspace: str" in code_rules()


def test_optional_libraries_lists_the_extras_a_tool_may_lazy_import():
    text = optional_libraries()
    print(text)
    lines = dict(line.split(": ", 1) for line in text.splitlines())
    assert "pandas" in lines["stats"] and "pypdf" in lines["documents"]
    assert not {"dev", "docs", "all", "examples", "build"} & set(lines)
    # import names, as lazy_import takes them, not distribution names
    assert "docx" in lines["documents"].split(", ") and "python-docx" not in lines["documents"]
    assert "PIL.Image" in lines["images"].split(", ") and "pillow" not in lines["images"]
    assert "serial" in lines["devices"].split(", ") and "pyserial" not in lines["devices"]


def test_tool_names_are_refused_when_they_cannot_be_saved(tmp_path):
    (tmp_path / "taken.py").write_text("def taken(): pass\n")
    for name, reason in (("read_file", "built-in"), ("2words", "identifier"), ("class", "identifier"),
                         ("json", "standard library"), ("taken", "already exists")):
        refused = tool_name_refused(name, tmp_path)
        print(name, refused)
        assert refused and reason in refused
    assert tool_name_refused("word_count", tmp_path) is None
    plan = {"name": "counter"}
    assert tool_plan_problems(plan, "", str(tmp_path)) == []
    assert "named 'word_count'" in tool_plan_problems(plan, "word_count", str(tmp_path))[0]
    found = tool_plan_problems({"name": "web_fetch"}, "", str(tmp_path))
    print(found)
    assert found == ["choose another name: 'web_fetch' is a built-in tool"]


def test_tool_new_refuses_a_bad_name_before_running(tmp_path, capsys):
    (tmp_path / "taken.py").write_text("def taken(): pass\n")
    for name in ("shell", "not-a-name", "taken"):
        code = main(["tool", "new", "anything", "--name", name, "--to", str(tmp_path),
                     "--runs-dir", str(tmp_path / "runs")])
        err = capsys.readouterr().err
        print(name, code, err)
        assert code == 2 and err.startswith("error: ")
    assert not (tmp_path / "runs").exists()  # no run was started


def test_tool_problems_checks_the_interface():
    assert tool_problems({"code": CODE}, "word_count") == []
    cases = {
        "exactly one public function, 'word_count' (it defines: word_count, read)":
            CODE.replace("_read", "read"),
        "(it defines: none)": CODE.replace("def word_count", "def _count"),
        "without a type annotation: path": CODE.replace("path: str, encoding", "path, encoding"),
        "TypedDict class defined in word_count.py (class Result(TypedDict): ...), not dict":
            CODE.replace("-> WordCount", "-> dict"),
        "needs a docstring": CODE.replace('"""Count the whitespace-separated words in a text file in '
                                          'the workspace."""', ""),
        "import numpy, requests with orchestrator._lazy.lazy_import":
            "import requests\nfrom numpy.linalg import norm\nimport os.path\n" + CODE,
        "*args or **kwargs": CODE.replace('"utf-8", *, workspace', '"utf-8", *kw: str, workspace'),
    }
    for expected, code in cases.items():
        found = tool_problems({"code": code}, "word_count")
        print(found)
        assert len(found) == 1 and expected in found[0], expected
    lazy = CODE.replace("from pathlib", "from orchestrator._lazy import lazy_import\nfrom pathlib")
    assert tool_problems({"code": lazy}, "word_count") == []
    assert tool_problems({"code": "def word_count(:\n"}, "word_count") == []  # left to the tests check


def test_tool_passes_tests_runs_the_written_tests():
    ok = {"code": CODE, "tests": TESTS}
    assert tool_passes_tests(ok, "word_count") == []
    wrong = dict(ok, tests=TESTS.replace('"words": 3', '"words": 4'))
    found = tool_passes_tests(wrong, "word_count")
    print(found)
    assert len(found) == 1 and "test_word_count.py failed" in found[0]
    assert "FAILED test_counts_words" in found[0] and "passed test_refuses_paths_outside" in found[0]
    assert tool_passes_tests(wrong, "word_count", run=False) == []
    untested = tool_passes_tests(dict(ok, tests="def test_nothing():\n    pass\n"), "word_count")
    assert untested == ["no test calls word_count in test_word_count.py"]
    assert tool_passes_tests(dict(ok, code=" "), "word_count") == ["word_count.py is empty"]
    broken = tool_passes_tests(dict(ok, tests="def test_x(:\n"), "word_count")
    print(broken)
    assert broken and broken[0].startswith("test_word_count.py line 1")


def test_a_tool_no_pipeline_could_load_is_a_reported_problem():
    """A dict[str, str] parameter passes the interface check and its own tests, but tool_from_function
    refuses it: the tests check must say so, before the tool is saved."""
    code = CODE.replace('encoding: str = "utf-8"', 'options: dict[str, str] | None = None').replace(
        "_read(file, encoding)", '_read(file, (options or {}).get("encoding", "utf-8"))')
    tests = TESTS.replace("encoding=", "options=")
    assert tool_problems({"code": code}, "word_count") == []
    found = tool_passes_tests({"code": code, "tests": tests}, "word_count")
    print(found)
    assert len(found) == 1 and found[0].startswith("word_count.py cannot be used as a tool:")
    assert "unsupported parameter type" in found[0] and "dict[str, str]" in found[0]


def test_the_plan_prompt_lists_every_parameter_type_a_tool_may_take():
    text = (Path(__file__).parents[1] / "src/orchestrator/pipelines/tool.yaml").read_text()
    line = next(x for x in text.splitlines() if "Python type" in x)
    print(line)
    assert "..." not in line
    assert "str, int, float or bool; list[T]" in text and "(no dict, tuple, Any or a class)" in text


def test_running_written_tests_without_pytest_says_how_to_install_it(tmp_path):
    """With pytest really absent (a copy of site-packages without it, run with ``python -S``) and
    auto-install off, running written tests fails with the install command, for draft and tool alike."""
    import site

    packages = Path(next(p for p in site.getsitepackages() if p.endswith("site-packages")))
    hidden = {"pytest", "_pytest", "py.py"}
    sandbox = tmp_path / "site"
    sandbox.mkdir()
    for entry in packages.iterdir():
        if entry.name not in hidden and not entry.name.startswith("pytest-"):
            (sandbox / entry.name).symlink_to(entry)
    src = Path(__file__).resolve().parents[1] / "src"
    script = f"""
import importlib.util
from orchestrator.drafting import helpers_pass_tests, tool_passes_tests
from orchestrator.tools import ToolError
assert importlib.util.find_spec("pytest") is None, "pytest is still importable"
for check in (lambda: tool_passes_tests({{"code": {CODE!r}, "tests": {TESTS!r}}}, "word_count"),
              lambda: helpers_pass_tests({{"yaml": "", "helpers": {CODE!r}, "tests": {TESTS!r}}})):
    try:
        check()
    except ToolError as exc:
        print("ToolError:", exc)
    else:
        print("no error")
"""
    env = {**os.environ, "PYTHONPATH": f"{src}{os.pathsep}{sandbox}", "ORCHESTRATOR_AUTO_INSTALL": "0"}
    proc = subprocess.run([sys.executable, "-S", "-c", script], capture_output=True, text=True, env=env,
                          timeout=120)
    print(proc.stdout, proc.stderr[-2000:])
    if "pytest is still importable" in proc.stderr:
        pytest.skip("pytest could not be hidden from a child interpreter here")
    assert proc.returncode == 0
    lines = proc.stdout.splitlines()
    assert len(lines) == 2 and all(line.startswith("ToolError:") for line in lines)
    assert all('pip install "orchestrator[build]"' in line for line in lines)


def test_save_tool_writes_both_files_where_pipelines_find_them(tmp_path):
    # the pipeline below leaves out word_count's `encoding`, which has a default
    paths = save_tool("word_count", CODE, TESTS, str(tmp_path / "tools"))
    print(paths)
    assert Path(paths["code"]).read_text() == CODE.rstrip() + "\n"
    assert Path(paths["tests"]).read_text() == TESTS.rstrip() + "\n"
    assert Path(paths["code"]) == tmp_path / "tools" / "word_count.py"
    _counts_with_a_pipeline(tmp_path, "one two three four five\n")


def test_tool_list_shows_builtin_and_saved(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    (home / ".config/orchestrator/tools").mkdir(parents=True)
    (home / ".config/orchestrator/tools/shout.py").write_text(
        'def shout(text: str) -> str:\n    """Upper-case some text.\n\n    More."""\n'
        '    return text.upper()\n')
    save_tool("word_count", CODE, TESTS, str(tmp_path / "project" / "tools"))
    (tmp_path / "project" / "tools" / "notes.py").write_text("x = 1\n")  # not a tool: no function notes
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path / "project")
    assert main(["tool", "list"]) == 0
    out = capsys.readouterr().out
    print(out)
    lines = out.splitlines()
    assert len(lines) == len(BUILTIN_TOOLS) + 2
    assert any(line.startswith("read_file") and "built-in  Read a text file from the workspace." in line
               for line in lines)
    shell_line = next(line for line in lines if line.startswith("shell "))
    assert shell_line.split()[1:4] == ["built-in", "[code]", "Run"]
    assert sum("[code]" in line for line in lines) == len(CODE_TOOLS)
    assert lines[-2].split() == ["word_count", "tools/word_count.py", "Count", "the", "whitespace-separated",
                                 "words", "in", "a", "text", "file", "in", "the", "workspace."]
    assert lines[-1].endswith("shout.py  Upper-case some text.") and lines[-1].startswith("shout ")
    assert "notes" not in out and "test_word_count" not in out


def _counts_with_a_pipeline(base: Path, text: str) -> dict:
    """Run a pipeline that calls the saved tool ``word_count`` by bare name on a real file; return
    its result after checking that it holds the file's word count."""
    source = (base / "tools" / "word_count.py").read_text()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "word_count")
    positional = fn.args.posonlyargs + fn.args.args
    defaulted = positional[len(positional) - len(fn.args.defaults):] if fn.args.defaults else []
    defaulted += [a for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True) if d is not None]
    params = [a.arg for a in positional + fn.args.kwonlyargs
              if a not in defaulted and a.arg not in ("workspace", "context")]
    print("required parameters:", params)
    assert len(params) == 1, f"counting a file's words should need only its path, not {params}"
    (base / "pipeline.yaml").write_text(
        "name: count\nsteps:\n"
        f"  - {{id: count, tool: word_count, args: {{{params[0]}: notes.txt}}}}\n"
        "outputs:\n  result: $count\n")
    workspace = base / "ws"
    workspace.mkdir()
    (workspace / "notes.txt").write_text(text)
    result = run(base / "pipeline.yaml", {}, workspace=workspace, runs_dir=base / "runs").outputs["result"]
    print("result:", result)
    counts = [v for v in result.values() if isinstance(v, int) and not isinstance(v, bool)]
    assert len(text.split()) in counts, f"no field of {result} is the word count {len(text.split())}"
    return result


@pytest.mark.live
def test_tool_new_live_anthropic(tmp_path, anthropic_model):
    _build_word_count(tmp_path, anthropic_model)


@pytest.mark.live
def test_tool_new_live_local(tmp_path, request):
    if os.environ.get("ORCHESTRATOR_TEST_LMSTUDIO") != "1":
        pytest.skip("the tool builder's LM Studio run is opt-in, since it shares the local model with "
                    "other work: set ORCHESTRATOR_TEST_LMSTUDIO=1 to run it")
    _build_word_count(tmp_path, request.getfixturevalue("lmstudio_model"))


def _build_word_count(tmp_path: Path, model: str) -> None:
    """``orchestrator tool new`` builds word_count with ``model``; its tests pass under pytest, and a
    pipeline that names it bare counts a real file's words."""
    folder = tmp_path / "tools"
    started = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "orchestrator.cli", "tool", "new",
         "count the words in a text file in the workspace", "--name", "word_count", "--to", str(folder),
         "--model", model, "--runs-dir", str(tmp_path / "runs")],
        capture_output=True, text=True, timeout=3600, cwd=tmp_path)
    seconds = time.monotonic() - started
    print(proc.stderr[-6000:])
    run_dir = next((tmp_path / "runs").iterdir())
    usage = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    tokens = sum(e.get("input_tokens", 0) + e.get("output_tokens", 0) for e in usage)
    print(f"seconds={seconds:.0f} tokens={tokens} run={run_dir}")
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert (folder / "word_count.py").is_file() and (folder / "test_word_count.py").is_file()
    print((folder / "word_count.py").read_text())
    print((folder / "test_word_count.py").read_text())
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            "test_word_count.py"], capture_output=True, text=True, cwd=folder, timeout=600)
    print(tests.stdout[-3000:])
    assert tests.returncode == 0, tests.stdout[-3000:] + tests.stderr[-2000:]
    _counts_with_a_pipeline(tmp_path, "The quick brown fox\njumps over\n\nthe lazy dog.\n")
