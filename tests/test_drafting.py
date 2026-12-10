"""The draft pipeline's code steps and checks, on real outlines and real pipeline YAML."""

from pathlib import Path

from orchestrator import load_pipeline, validate
from orchestrator.drafting import (
    DRAFT_PIPELINE,
    outline_items,
    plan_covers_outline,
    syntax_reference,
    yaml_matches_plan,
    yaml_problems,
)

OUTLINE = """1. Search the web for recent papers on X
2. For each paper:
   - fetch the abstract
   - summarize it in 2 sentences
3) Rank them by relevance
   and keep the top 5
- write a report"""

GOOD_YAML = """
name: t
inputs:
  topic: string
steps:
  - id: search
    instruction: "Find papers on {{topic}}"
    inputs: {topic: $inputs.topic}
    output: 'list[string]'
outputs:
  papers: $search
"""


def test_outline_items_numbers_nests_and_joins_continuations():
    items = outline_items(OUTLINE)
    print(items)
    assert [i["id"] for i in items] == ["1", "2", "2.1", "2.2", "3", "4"]
    assert items[4]["text"] == "Rank them by relevance and keep the top 5"
    assert items[2]["text"] == "fetch the abstract"


def test_lettered_sub_items_nest():
    items = outline_items("1. For each chapter:\n   a. split it\n   (b) summarize\n2. Combine")
    print(items)
    assert [(i["id"], i["text"]) for i in items] == [
        ("1", "For each chapter:"), ("1.1", "split it"), ("1.2", "summarize"), ("2", "Combine")]


def test_outline_without_markers_uses_lines():
    assert outline_items("read the file\n\nsummarize it\n") == [
        {"id": "1", "text": "read the file"}, {"id": "2", "text": "summarize it"}]


def test_plan_must_cover_every_item_and_cite_real_ones():
    items = outline_items(OUTLINE)
    plan = {"steps": [{"id": "a", "covers": ["1"]}, {"id": "b", "covers": ["2.1", "2.2"]},
                      {"id": "c", "covers": ["3", "9"]}]}
    found = plan_covers_outline(plan, items)
    print(found)
    assert any("'9'" in f for f in found)            # cites a missing item
    assert any("outline item 4 " in f for f in found)  # item 4 uncovered
    assert not any("outline item 2 " in f for f in found)  # parent covered by its children


def test_yaml_checks():
    assert yaml_problems({"yaml": GOOD_YAML}) == []
    assert yaml_problems({"yaml": "name: t\nsteps: [{id: a}]"})
    plan = {"steps": [{"id": "search"}, {"id": "rank"}], "inputs": [{"name": "topic"}],
            "outputs": [{"name": "papers"}, {"name": "report"}]}
    found = yaml_matches_plan({"yaml": GOOD_YAML}, plan)
    print(found)
    assert found == ["planned step 'rank' is missing from the pipeline",
                     "planned output 'report' is missing from the pipeline"]


def test_draft_pipeline_is_valid_and_has_its_reference():
    validate(load_pipeline(DRAFT_PIPELINE))
    assert "for_each" in syntax_reference()
    assert Path(DRAFT_PIPELINE).is_file()
