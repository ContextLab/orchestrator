"""`orchestrator plot`: the chart covers every step, links data flow correctly, nests sub-pipelines
and is safe against text that looks like HTML."""

import json
import re
from pathlib import Path

import pytest

from orchestrator import load_pipeline, load_yaml_text, parse_pipeline
from orchestrator.cli import main
from orchestrator.plot import plot_html
from orchestrator.spec import StepBase

ROOT = Path(__file__).parent.parent
PIPELINES = sorted([*ROOT.glob("examples/*/pipeline.yaml"), *ROOT.glob("docs/tutorials/*/pipeline.yaml")])


def nodes_of(html: str) -> dict:
    return json.loads(re.search(r'<script type="application/json" id="nodes">(.*?)</script>', html, re.S)[1])


def step_ids(steps: list[StepBase]) -> set[str]:
    out = set()
    for s in steps:
        out.add(s.id)
        out |= step_ids(getattr(s, "steps", None) or getattr(s, "parallel", None) or [])
    return out


@pytest.mark.parametrize("path", PIPELINES, ids=lambda p: p.parent.name)
def test_every_step_is_drawn_and_clickable(path):
    pipeline = load_pipeline(path)
    html = plot_html(pipeline)
    nodes = nodes_of(html)
    top = {k for k in nodes if "/" not in k}
    print(path.parent.name, sorted(top))
    assert top == step_ids(pipeline.steps) | {"inputs", "outputs"}
    for key in nodes:  # every node has an element to click
        assert f'data-node="{key}"' in html
    for key, node in nodes.items():  # links point at real nodes, both ways
        for source in node["reads"]:
            assert key in nodes[source]["readBy"]
    assert "http://" not in html and "https://" not in html.split("<script")[0]  # no external assets


def test_data_flow_of_the_loops_tutorial():
    nodes = nodes_of(plot_html(load_pipeline(ROOT / "docs/tutorials/03-parallel-and-loops/pipeline.yaml")))
    print({k: v["reads"] for k, v in nodes.items()})
    assert nodes["edit"]["reads"] == ["draft", "headlines"]  # $draft, and $article from the for_each
    assert nodes["refine"]["reads"] == ["draft", "edit"]      # until $edit.approved; collect uses $draft
    assert nodes["headlines"]["reads"] == ["inputs"]
    assert set(nodes["outputs"]["reads"]) == {"headlines", "theme", "best"}
    assert nodes["edit"]["kind"] == "agent" and nodes["refine"]["kind"] == "loop"


def test_sub_pipeline_files_are_drawn_inside_their_step():
    html = plot_html(load_pipeline(ROOT / "docs/tutorials/05-composing/pipeline.yaml"))
    nodes = nodes_of(html)
    assert {"one/forward", "one/back", "one/compare"} <= set(nodes)
    assert nodes["one/back"]["reads"] == ["one/forward"]
    assert "show the steps of" in html
    # a pipeline written during the run cannot be drawn ahead of time, and the panel says so
    assert any("written while the run happens" in str(s) for s in nodes["trial"]["sections"])


def test_text_that_looks_like_html_is_escaped(tmp_path):
    p = parse_pipeline(load_yaml_text("""
name: "<b>x</b>"
steps:
  - id: a
    instruction: "Close the tag </script><script>alert(1)</script> and <img src=x>"
    output: string
outputs: {r: $a}
"""), base_dir=tmp_path)
    html = plot_html(p)
    assert "<script>alert(1)" not in html and "<b>x</b>" not in html
    assert nodes_of(html)["a"]["sections"][0][1].startswith("Close the tag </script>")


def test_cli_writes_the_chart(tmp_path, capsys):
    out = tmp_path / "chart.html"
    assert main(["plot", str(ROOT / "examples/fact-check/pipeline.yaml"), "-o", str(out)]) == 0
    assert out.read_text().startswith("<!DOCTYPE html>")
    assert "fact-check" in out.read_text()
