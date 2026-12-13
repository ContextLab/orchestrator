"""The documentation's YAML must be right: every ```yaml block in the docs and README parses, every
complete pipeline among them (top-level 'name:' and 'steps:') validates, and so do the tutorial files."""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from orchestrator import load_pipeline, parse_pipeline, validate

ROOT = Path(__file__).parent.parent
TUTORIALS = sorted((ROOT / "docs" / "tutorials").glob("*/*.yaml"))
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def all_blocks():
    for page in PAGES:
        for i, block in enumerate(re.findall(r"```yaml\n(.*?)```", page.read_text(), re.DOTALL)):
            yield pytest.param(block, id=f"{page.relative_to(ROOT)}#{i}")


def pipeline_blocks():
    for param in all_blocks():
        data = yaml.safe_load(param.values[0])
        if isinstance(data, dict) and "name" in data and "steps" in data:
            yield param


def test_there_are_tutorials():
    assert len(TUTORIALS) >= 6


@pytest.mark.parametrize("path", TUTORIALS, ids=lambda p: str(p.relative_to(ROOT / "docs" / "tutorials")))
def test_tutorial_pipeline_validates(path):
    validate(load_pipeline(path))


@pytest.mark.parametrize("block", list(all_blocks()))
def test_every_yaml_block_in_docs_parses(block):
    yaml.safe_load(block)


@pytest.mark.parametrize("block", list(pipeline_blocks()))
def test_pipeline_in_docs_validates(block, tmp_path):
    validate(parse_pipeline(yaml.safe_load(block), base_dir=tmp_path))


# ------------------------------------------------------------------ the generated tool reference
GENERATOR = ROOT / "scripts" / "gen_tool_docs.py"
TOOLS_PAGE = ROOT / "docs" / "tools.md"


def load_generator():
    spec = importlib.util.spec_from_file_location("gen_tool_docs", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tool_reference_is_current():
    """docs/tools.md is generated: regenerating it (python scripts/gen_tool_docs.py) must change nothing."""
    assert TOOLS_PAGE.read_text() == load_generator().render(), (
        "docs/tools.md is out of date: run `python scripts/gen_tool_docs.py`")


def test_tool_reference_is_deterministic():
    generator = load_generator()
    assert generator.render() == generator.render()


def test_tool_reference_covers_every_tool_and_names_no_machine_paths():
    from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS

    page = TOOLS_PAGE.read_text()
    for name in BUILTIN_TOOLS:
        assert f"### `{name}`" in page, name
    assert page.count("**Runs code as you.**") == len(CODE_TOOLS)
    assert str(ROOT) not in page and str(Path.home()) not in page


def test_the_generator_writes_only_when_asked(tmp_path):
    """A copy of the generator next to a planted docs/tools.md: --help and --check write nothing
    (--check fails on the stale page), a wrong option fails, and the plain command writes the page."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "docs").mkdir()
    script = tmp_path / "scripts" / "gen_tool_docs.py"
    script.write_text(GENERATOR.read_text())
    page = tmp_path / "docs" / "tools.md"
    page.write_text("a stale page\n")

    def generate(*args):
        out = subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True)
        print(args, out.returncode, out.stdout, out.stderr, sep="\n")
        return out

    shown = generate("--help")
    assert shown.returncode == 0 and "usage:" in shown.stdout and "--check" in shown.stdout
    assert page.read_text() == "a stale page\n"
    checked = generate("--check")
    assert checked.returncode == 1 and "out of date" in checked.stdout + checked.stderr
    assert page.read_text() == "a stale page\n"
    assert generate("--wrong").returncode == 2 and page.read_text() == "a stale page\n"
    assert generate().returncode == 0 and page.read_text() == load_generator().render()
    assert generate("--check").returncode == 0


def test_generating_the_reference_imports_no_optional_library():
    code = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('g', sys.argv[1]); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); m.render(); "
            "print([n for n in ('torch', 'diffusers', 'pandas', 'pypdf', 'playwright', 'faster_whisper', "
            "'sentence_transformers', 'pyarrow', 'scipy') if n in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code, str(GENERATOR)], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "[]", out.stdout


def tool_examples():
    from orchestrator.tools import BUILTIN_TOOLS

    generator = load_generator()
    for name in sorted(BUILTIN_TOOLS):
        yield pytest.param(name, generator.example_step(BUILTIN_TOOLS[name]), id=name)


@pytest.mark.parametrize(("name", "step"), list(tool_examples()))
def test_each_tool_example_is_a_valid_step(name, step, tmp_path):
    """The example on the page, put in a pipeline, passes `orchestrator validate`."""
    validate(parse_pipeline({"name": "example", "steps": yaml.safe_load(step)}, base_dir=tmp_path))
    assert f"tool: {name}" in step


def _reached_needs(spec):
    """``(extras, programs, unresolved)`` a tool can reach: lazy_import and system_program calls in its
    function and, transitively, in every function of orchestrator.tools it names (a bare name or
    ``module.name``), found by walking the source. A call whose extra or program is not a string
    literal is *unresolved*, unless the extra is a parameter of its function (a helper like
    ``_dataframe(context, path, extra)``): then the string literals at each call of the helper count."""
    import ast
    import inspect
    import textwrap
    import types

    extras, programs, unresolved, seen = set(), set(), [], set()

    def tools_function(obj):
        return (isinstance(obj, types.FunctionType) and obj.__module__.startswith("orchestrator.tools")
                and not obj.__module__.endswith("tools.core"))

    def walk(fn, extra_args=()):
        if (fn, extra_args) in seen:
            return
        seen.add((fn, extra_args))
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        params = {a.arg for a in ast.walk(tree.body[0].args) if isinstance(a, ast.arg)}
        called = {id(c.func): c for c in ast.walk(tree) if isinstance(c, ast.Call)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "lazy_import":
                    arg = node.args[1]
                    if isinstance(arg, ast.Constant):
                        extras.add(arg.value)
                    elif isinstance(arg, ast.Name) and arg.id in params:
                        extras.update(extra_args)
                    else:
                        unresolved.append(f"{fn.__qualname__}: lazy_import({ast.unparse(arg)})")
                elif node.func.id == "system_program":
                    arg = node.args[0]
                    if isinstance(arg, ast.Constant):
                        programs.add(arg.value)
                    else:
                        unresolved.append(f"{fn.__qualname__}: system_program({ast.unparse(arg)})")
            target = None
            if isinstance(node, ast.Name):
                target = fn.__globals__.get(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                owner = fn.__globals__.get(node.value.id)
                target = getattr(owner, node.attr, None) if isinstance(owner, types.ModuleType) else None
            if tools_function(target):
                # string literals passed to the helper stand for an extra it takes as a parameter
                call = called.get(id(node))
                literals = tuple(a.value for a in [*call.args, *(k.value for k in call.keywords)]
                                 if isinstance(a, ast.Constant) and isinstance(a.value, str)) if call else ()
                walk(target, literals)

    if not spec.fn.__module__.endswith("tools.core"):  # a hand-written tool; else a wrapper
        walk(spec.fn)
    for cell in spec.fn.__closure__ or ():  # tool_from_function's wrapper holds the function it wraps
        if tools_function(cell.cell_contents):
            walk(cell.cell_contents)
    return extras, programs, unresolved


# system_program calls whose program is a variable: the programs they can be given
DYNAMIC_PROGRAMS = {"compile_latex": {"pdflatex", "xelatex", "lualatex", "bibtex", "biber"}}


def test_declared_extras_and_programs_match_what_each_tool_reaches():
    """Per tool: the EXTRAS declared for it are exactly the extras its code (and the helpers it calls,
    in any tool module) import, its PROGRAMS cover every program it looks up with system_program, and
    every extra exists in pyproject.toml. Nothing that cannot be resolved passes silently."""
    import tomllib

    from orchestrator.tools import _MODULES

    pyproject_extras = set(tomllib.loads((ROOT / "pyproject.toml").read_text())
                           ["project"]["optional-dependencies"])
    problems = []
    for module in _MODULES:
        extras_decl, programs_decl = getattr(module, "EXTRAS", {}), getattr(module, "PROGRAMS", {})
        tools = {t.name for t in module.TOOLS}
        if unknown := (set(extras_decl) | set(programs_decl)) - tools:
            problems.append(f"{module.__name__}: declarations for unknown tools {sorted(unknown)}")
        for spec in module.TOOLS:
            extras, programs, unresolved = _reached_needs(spec)
            dynamic = DYNAMIC_PROGRAMS.get(spec.name, set())
            if dynamic:  # its variable system_program calls are covered by DYNAMIC_PROGRAMS
                unresolved = [u for u in unresolved if "system_program(" not in u]
            declared_e = set(extras_decl.get(spec.name, ()))
            declared_p = set(programs_decl.get(spec.name, ()))
            if unresolved:
                problems.append(f"{spec.name}: cannot resolve {unresolved}")
            if extras != declared_e:
                problems.append(f"{spec.name}: code needs extras {sorted(extras)}, "
                                f"declared {sorted(declared_e)}")
            if missing := (programs | dynamic) - declared_p:
                problems.append(f"{spec.name}: programs {sorted(missing)} undeclared")
            if declared_e - pyproject_extras:
                problems.append(f"{spec.name}: no such extra {sorted(declared_e - pyproject_extras)}")
    assert not problems, "\n".join(problems)


def test_the_latex_engines_are_the_declared_dynamic_programs():
    from orchestrator.tools.documents import BIBLIOGRAPHY_MODES, LATEX_ENGINES

    bibliography_tools = set(BIBLIOGRAPHY_MODES) & {"bibtex", "biber"}
    assert set(LATEX_ENGINES) | bibliography_tools == DYNAMIC_PROGRAMS["compile_latex"]


def test_pipelines_md_lists_every_builtin_tool_once_in_its_kinds_table():
    from orchestrator.tools import BUILTIN_TOOLS

    text = (ROOT / "docs" / "pipelines.md").read_text()
    section = text[text.index("\n## Tools\n"):text.index("\n### Scratchpad")]
    rows = "\n".join(line for line in section.splitlines() if line.startswith("| ") and "`" in line)
    listed = re.findall(r"`([a-z_0-9]+)`", rows)
    assert sorted(listed) == sorted(BUILTIN_TOOLS), (
        "missing or listed twice", set(listed) ^ set(BUILTIN_TOOLS))


def test_pipelines_md_names_every_code_tool_where_generated_pipelines_are_described():
    """The pipeline-builder's model reads docs/pipelines.md and is told not to use code tools: the
    paragraph on generated pipelines lists them all by name, and exactly CODE_TOOLS."""
    import re

    from orchestrator.tools import CODE_TOOLS

    text = " ".join((ROOT / "docs" / "pipelines.md").read_text().split())
    start = text.index("every tool that counts as a code tool (")
    listed = re.findall(r"`(\w+)`", text[start:text.index(")", start)])
    print(listed)
    assert sorted(listed) == sorted(CODE_TOOLS), ("missing or not a code tool", set(listed) ^ CODE_TOOLS)


def test_the_drafting_reference_has_every_tool_signature_and_stays_small():
    from orchestrator.drafting import syntax_reference
    from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS
    from orchestrator.tools.core import tool_signature

    reference = syntax_reference()
    for name, spec in sorted(BUILTIN_TOOLS.items()):
        assert tool_signature(spec, name in CODE_TOOLS) in reference, name
    assert "read_file(path: string, start_line?: integer = null, end_line?: integer = null) -> {" in reference
    signatures = reference[reference.index("## Tool signatures"):]
    legend = signatures[:signatures.index("```text")]
    assert "`opt?:` marks a parameter that may be left out" in legend
    assert "`[code]` marks a code tool" in legend
    print(f"reference {len(reference)} characters, signatures {len(signatures)}")
    assert len(signatures) < 25_000 and len(reference) < 50_000  # the old table alone was 39 000
