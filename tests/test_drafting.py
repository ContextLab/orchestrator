"""The draft pipeline's code steps and checks, on real outlines and real pipeline YAML."""

from pathlib import Path

from orchestrator import load_pipeline, validate
from orchestrator.drafting import (
    DRAFT_PIPELINE,
    helpers_pass_tests,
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


HELPER_YAML = """
name: t
inputs:
  text: string
steps:
  - id: words
    function: helpers.py:count_words
    inputs: {text: $inputs.text}
    output: integer
outputs:
  words: $words
"""

HELPERS = '''
def count_words(text: str) -> int:
    """Number of whitespace-separated words."""
    return len(text.split())
'''

PASSING_TESTS = '''
from helpers import count_words


def test_count_words():
    got = count_words("one two  three")
    print("got", got)
    assert got == 3
'''


def test_yaml_problems_finds_function_steps_in_the_drafted_helpers():
    found = yaml_problems({"yaml": HELPER_YAML, "helpers": HELPERS, "tests": ""})
    print(found)
    assert found == []
    missing = yaml_problems({"yaml": HELPER_YAML, "helpers": "", "tests": ""})
    print(missing)
    assert any("helpers.py" in p for p in missing)


def test_helpers_pass_tests_runs_the_drafted_tests():
    ok = {"yaml": HELPER_YAML, "helpers": HELPERS, "tests": PASSING_TESTS}
    assert helpers_pass_tests(ok) == []
    wrong = dict(ok, tests=PASSING_TESTS.replace("== 3", "== 4"))
    found = helpers_pass_tests(wrong)
    print(found)
    assert len(found) == 1 and "FAILED test_count_words" in found[0] and "AssertionError" in found[0]
    # not run when asked not to, but still checked for syntax and coverage
    assert helpers_pass_tests(wrong, run=False) == []


def test_helpers_pass_tests_needs_a_test_for_every_public_helper():
    extra = HELPERS + '\n\ndef shout(text: str) -> str:\n    """Upper case."""\n    return text.upper()\n'
    found = helpers_pass_tests({"yaml": HELPER_YAML, "helpers": extra, "tests": PASSING_TESTS})
    print(found)
    assert found == ["no test calls shout in test_helpers.py"]
    broken = helpers_pass_tests({"yaml": HELPER_YAML, "helpers": "def f(:\n", "tests": ""})
    print(broken)
    assert broken and broken[0].startswith("helpers.py line 1")
    assert helpers_pass_tests({"yaml": HELPER_YAML, "helpers": "", "tests": ""}) == []


def test_drafted_tests_get_the_environment_and_a_test_model(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_PROBE", "visible")
    probe = PASSING_TESTS + '''

def test_environment():
    import os
    print(os.environ["ORCHESTRATOR_TEST_MODEL"])
    assert os.environ["ORCHESTRATOR_PROBE"] == "visible"
    assert os.environ["ORCHESTRATOR_TEST_MODEL"] == "lmstudio:some/model"
    assert os.path.samefile(os.environ["HOME"], os.getcwd())  # a throwaway home, not the user's
'''
    found = helpers_pass_tests({"yaml": HELPER_YAML, "helpers": HELPERS, "tests": probe},
                               model="lmstudio:some/model")
    print(found)
    assert found == []


def test_validating_a_draft_never_runs_its_helpers(tmp_path):
    marker = tmp_path / "ran.txt"
    loud = HELPERS + f"\nopen({str(marker)!r}, 'w').write('imported')\n"
    found = yaml_problems({"yaml": HELPER_YAML, "helpers": loud, "tests": ""})
    print(found)
    assert found == [] and not marker.exists()
    # anything but helpers.py:<function> is refused before the validator imports it, however it is written
    sneaky = {
        "os:system": HELPER_YAML.replace("helpers.py:count_words", "os:system"),
        "subprocess:run": HELPER_YAML.replace("function: helpers.py:count_words",
                                              '"function": "subprocess:run"'),
        "shutil:rmtree": HELPER_YAML + "tools:\n  wipe: shutil:rmtree\n",
        "helpers.py:../x.py:f": HELPER_YAML.replace("helpers.py:count_words", "helpers.py:../x.py:f"),
        "builtins:exec": HELPER_YAML.replace("steps:\n", "steps:\n  - {id: z, function: 'builtins:exec'}\n"),
    }
    for ref, text in sneaky.items():
        found = yaml_problems({"yaml": text, "helpers": HELPERS, "tests": ""})
        print(ref, found)
        assert len(found) == 1 and found[0].endswith(ref), ref
    # a sub-pipeline outside the draft's folder would bring its own functions into validation
    for path in ("/Users/x/pipeline.yaml", "../other/pipeline.yaml", "~/p.yaml"):
        text = HELPER_YAML.replace("steps:\n", f"steps:\n  - {{id: sub, pipeline: '{path}'}}\n")
        found = yaml_problems({"yaml": text, "helpers": HELPERS, "tests": ""})
        print(path, found)
        assert found == [f"pipeline steps may only name files beside the drafted pipeline, not {path}"]
