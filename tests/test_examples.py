"""Every example pipeline must validate (their helper functions must import, references resolve, ...)."""

from pathlib import Path

import pytest

from orchestrator import load_pipeline, validate

EXAMPLES = sorted((Path(__file__).parent.parent / "examples").glob("*/pipeline.yaml"))


def test_there_are_examples():
    assert EXAMPLES


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.parent.name)
def test_example_validates(path):
    validate(load_pipeline(path))
    readme = path.parent / "README.md"
    assert readme.exists(), f"{path.parent.name} needs a README.md"
