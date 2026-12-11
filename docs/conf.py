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
exclude_patterns = ["_build", "tutorials/*/README.md", "superpowers"]

autodoc_member_order = "bysource"
autodoc_typehints = "description"

html_theme = "furo"
html_title = "orchestrator"
autodoc_preserve_defaults = True

# Flow charts (`orchestrator plot`) of every example and tutorial pipeline, drawn on every build so they
# always match the YAML. Pages link to them under _static/charts/.
def _draw_charts() -> None:
    from orchestrator.plot import plot_file

    root = Path(__file__).resolve().parents[1]
    out = Path(__file__).resolve().parent / "_static" / "charts"
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(root.glob("examples/*/pipeline.yaml")):
        plot_file(path, out / f"{path.parent.name}.html")
    for path in sorted(root.glob("docs/tutorials/*/pipeline.yaml")):
        plot_file(path, out / f"tutorial-{path.parent.name[:2]}.html")


_draw_charts()
html_static_path = ["_static"]
