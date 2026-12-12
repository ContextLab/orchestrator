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


def test_declared_extras_and_programs_match_the_code():
    """A tool module lists what its tools need in EXTRAS and PROGRAMS; the lazy_import and
    system_program calls in its source must agree, and every extra must exist in pyproject.toml."""
    import ast
    import tomllib

    from orchestrator.tools import _MODULES

    declared_extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    for module in _MODULES:
        tools = {t.name for t in module.TOOLS}
        extras, programs = getattr(module, "EXTRAS", {}), getattr(module, "PROGRAMS", {})
        assert set(extras) | set(programs) <= tools, module.__name__
        used_extras, used_programs = set(), set()
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args:
                if node.func.id == "lazy_import" and isinstance(node.args[1], ast.Constant):
                    used_extras.add(node.args[1].value)
                if node.func.id == "system_program" and isinstance(node.args[0], ast.Constant):
                    used_programs.add(node.args[0].value)
        listed_extras = {e for v in extras.values() for e in v}
        listed_programs = {p for v in programs.values() for p in v}
        assert used_extras <= listed_extras, (module.__name__, used_extras - listed_extras)
        assert used_programs <= listed_programs, (module.__name__, used_programs - listed_programs)
        assert listed_extras <= set(declared_extras), (module.__name__, listed_extras - set(declared_extras))
