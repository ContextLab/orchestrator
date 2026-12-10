"""Sphinx configuration for the orchestrator documentation (https://orc.readthedocs.io)."""

import sys
from importlib.metadata import version as _version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

project = "orchestrator"
author = "Contextual Dynamics Laboratory"
copyright = "2026, Contextual Dynamics Laboratory"
release = _version("orchestrator")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build", "tutorials/*/README.md"]

autodoc_member_order = "bysource"
autodoc_typehints = "description"

html_theme = "furo"
html_title = "orchestrator"
autodoc_preserve_defaults = True
