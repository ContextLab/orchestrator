"""Parsing and static validation: every mistake is reported, with its location, before anything runs."""

import pytest

from orchestrator import PipelineError, load_yaml_text, parse_pipeline, problems, validate


def check(yaml_text: str) -> list[str]:
    try:
        validate(parse_pipeline(load_yaml_text(yaml_text)))
    except PipelineError as exc:
        print("\n".join(exc.problems))
        return exc.problems
    return []


def test_valid_pipeline_reports_types_of_every_step():
    pipeline = parse_pipeline(load_yaml_text("""
name: ok
inputs:
  topic: string
  n: {type: integer, default: 3, description: how many}
models: {default: "lmstudio:some-model", reviewer: "anthropic:claude-haiku-5-5"}
steps:
  - id: ideas
    instruction: List {{n}} ideas about {{topic}}.
    inputs: {topic: $inputs.topic, n: $inputs.n}
    output: {ideas: [{title: string, score: number}]}
  - id: each
    for_each: $ideas.ideas
    as: idea
    max_parallel: 3
    steps:
      - id: expand
        instruction: Expand {{idea.title}}.
        inputs: {idea: $idea}
        output: {text: string, words: integer}
  - id: best
    value: "max([e.words for e in $each])"
  - id: polish
    until: $review.ok or $iteration >= 2
    max_iterations: 3
    steps:
      - id: draft
        instruction: Improve. Feedback so far {{fb}}
        inputs: {fb: $previous.review.notes}
        output: string
      - id: review
        instruction: Review {{d}}
        inputs: {d: $draft}
        output: {ok: boolean, notes: string}
outputs:
  final: $polish
  first_title: $ideas.ideas[0].title
"""))
    types = validate(pipeline)
    assert str(types["each"]) == "list[{text: string, words: integer}]"
    assert str(types["polish"]) == "{ok: boolean, notes: string}"
    assert types["best"].kind == "any"


@pytest.mark.parametrize(
    "body, expected",
    [
        # references
        ("""
  - id: a
    value: $nothing.here""", "'$nothing' is not available"),
        ("""
  - id: a
    instruction: x
    output: {title: string}
  - id: b
    value: $a.titel""", "no field 'titel'"),
        ("""
  - id: a
    value: $b
  - id: b
    value: 1""", "'$b' is not available"),  # forward reference
        # placeholders
        ("""
  - id: a
    instruction: Write about {{topic}}.""", "uses 'topic', which is not one of the inputs"),
        ("""
  - id: a
    instruction: Write about {{t.name}}.
    inputs: {t: $inputs}""", "no field 'name'"),
        # ids, kinds, tools, models
        ("""
  - id: a
    value: 1
  - id: a
    value: 2""", "duplicate step id"),
        ("""
  - id: a
    instruction: x
    value: 1""", "more than one kind key"),
        ("""
  - id: a
    descrption: typo""", "say what the step does"),
        ("""
  - id: a
    instruction: x
    tools: [teleport]""", "unknown tool 'teleport'"),
        ("""
  - id: a
    instruction: x
    model: nonsense""", "neither an alias"),
        ("""
  - id: a
    tool: shell
    args: {cmd: ls}""", "needs args: command"),
        ("""
  - id: a
    instruction: x
    output: {stuff: any}""", "concrete types"),
        ("""
  - id: a
    function: helpers_missing.py:f""", "function file not found"),
        # control flow
        ("""
  - id: a
    for_each: $inputs
    steps: [{id: b, value: 1}]""", "expects a list"),
        ("""
  - id: a
    until: true
    steps: [{id: b, value: 1}]""", "max_iterations"),
        ("""
  - id: p
    parallel:
      - {id: x, value: 1}
      - {id: y, value: $x}""", "'$x' is not available"),
        ("""
  - id: item
    value: 1""", "reserved"),
        ("""
  - id: a
    instruction: x
    check: [{review: {instruction: "judge {{thing}}"}}]""", "uses 'thing', which is not one of the inputs"),
    ],
)
def test_problems_are_reported(body, expected):
    found = check("name: t\nmodels: {default: 'lmstudio:m'}\nsteps:" + body)
    assert any(expected in p for p in found), found


def test_all_problems_are_reported_at_once():
    found = check("""
name: many
steps:
  - id: a
    value: $x
  - id: b
    instruction: "{{y}}"
  - id: c
    tool: nope
""")
    assert len(found) == 3


def test_bad_yaml_gets_a_quoting_hint():
    found = check("name: t\nsteps:\n  - id: a\n    instruction: x\n    output: list[{a: string}]\n")
    assert "quote" in found[0]


def test_unknown_top_level_key_and_missing_steps():
    found = check("name: t\nstep: []\n")
    assert any("unknown top-level key 'step'" in p for p in found)
    assert any("missing 'steps'" in p for p in found)


def test_input_default_must_match_its_type():
    found = check("name: t\ninputs: {n: {type: integer, default: lots}}\nsteps: [{id: a, value: 1}]")
    assert any("inputs.n.default" in p for p in found)


def test_problems_helper_for_generated_pipelines():
    assert problems("name: g\nsteps: [{id: a, value: '1 + 1'}]") == []
    found = problems("name: g\nsteps: [{id: a, value: $b}]")
    assert found and "'$b' is not available" in found[0]


def test_loop_previous_is_typed_from_the_body():
    found = check("""
name: t
models: {default: "lmstudio:m"}
steps:
  - id: loop
    until: $iteration >= 1
    max_iterations: 2
    steps:
      - id: d
        instruction: go {{p}}
        inputs: {p: $previous.d.missing_field}
        output: {text: string}
""")
    assert any("no field 'missing_field'" in p for p in found)


def test_single_braces_are_plain_text_and_bad_placeholders_are_caught():
    assert check("""
name: t
models: {default: "lmstudio:m"}
steps:
  - id: a
    instruction: 'Return JSON like {"k": 1} for {{x}}; code: def f(): return {}'
    inputs: {x: 1}
""") == []
    found = check("""
name: t
models: {default: "lmstudio:m"}
steps:
  - id: a
    instruction: "Hello {{ x + 1 }} and {{x.y}}"
    inputs: {x: 1}
""")
    assert any("is not an input name or field path" in p for p in found)


def test_on_error_null_may_be_written_unquoted():
    from orchestrator import load_yaml_text, parse_pipeline

    p = parse_pipeline(load_yaml_text("""
name: t
steps:
  - {id: a, value: "1 // 0", on_error: null}
"""))
    assert p.steps[0].on_error == "null"


def test_text_functions_reject_objects_and_suggest_the_text_field():
    """A tool step's result is an object; calling strip()/contains() on it is a validation error."""
    from orchestrator import load_yaml_text, parse_pipeline, problems, validate
    text = """
name: t
steps:
  - {id: doc, tool: read_file, args: {path: a.txt}}
  - id: short
    value: "len(strip($doc)) < 300 or contains($doc, 'x')"
  - id: ok
    value: "contains($doc.content, 'x') and contains(['a'], 'a') and lower($doc.path) != ''"
"""
    found = problems(text)
    print(found)
    assert len(found) == 2
    assert "strip() needs text, but $doc is {path: string, content: string}" in found[0]
    assert "$doc.content" in found[0]
    assert "contains() needs text or a list" in found[1]
    fixed = text.replace("strip($doc)", "strip($doc.content)").replace("contains($doc, 'x')",
                                                                    "contains($doc.content, 'x')")
    validate(parse_pipeline(load_yaml_text(fixed)))


def test_list_and_object_functions_check_their_argument_kind():
    from orchestrator import problems

    found = problems("""
name: t
inputs: {words: 'list[string]', record: '{a: integer}', text: string}
steps:
  - id: bad
    value: "unique($inputs.text) + keys($inputs.words) + [len($inputs.record)]"
  - id: good
    value: "count($inputs.text, 'ab') + count($inputs.words, 'x') + len(keys($inputs.record))"
""")
    print(found)
    assert [f.split(": ", 1)[1].split(" in ")[0] for f in found] == [
        "unique() needs a list, but $inputs.text is string",
        "keys() needs an object, but $inputs.words is list[string]",
        "len() needs text or a list, but $inputs.record is {a: integer}",
    ]
