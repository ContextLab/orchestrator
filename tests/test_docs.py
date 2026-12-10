"""The documentation's YAML must be right: every ```yaml block in the docs and README parses, every
complete pipeline among them (top-level 'name:' and 'steps:') validates, and so do the tutorial files."""

import re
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
