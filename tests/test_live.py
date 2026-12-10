"""Agent steps against real models.

Each test is skipped when its endpoint is unavailable (LM Studio not serving the test model, no API
key, or a rejected key). They print what the models answered so failures can be diagnosed.
"""

import json

import pytest

from orchestrator import run

pytestmark = pytest.mark.live

PROVIDERS = ["lmstudio_model", "anthropic_model", "openai_model", "hf_model"]


def run_with(pipeline, model, inputs=None):
    return run(pipeline, inputs, models={"*": model}, runs_dir=pipeline.base_dir / "runs", echo=None)


def events(result_or_dir):
    run_dir = getattr(result_or_dir, "run_dir", result_or_dir)
    return [json.loads(line) for line in (run_dir / "events.jsonl").open()]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_structured_extraction(provider, request, write_pipeline):
    model = request.getfixturevalue(provider)
    p = write_pipeline("""
        name: extract
        inputs:
          text: string
        steps:
          - id: people
            instruction: Extract every person mentioned in the text, with birth year if stated.
            inputs: {text: $inputs.text}
            output:
              people:
                - name: string
                  born: integer?
        outputs:
          people: $people.people
    """)
    text = ("Ada Lovelace, born in 1815, worked with Charles Babbage. "
            "Grace Hopper (born 1906) later wrote the first compiler. Their friend Sam was also there.")
    result = run_with(p, model, {"text": text})
    print(result.outputs)
    people = {x["name"]: x["born"] for x in result.outputs["people"]}
    assert people.get("Ada Lovelace") == 1815
    assert people.get("Grace Hopper") == 1906
    assert "Charles Babbage" in people and people["Charles Babbage"] is None


@pytest.mark.parametrize("provider", PROVIDERS)
def test_agent_must_use_a_tool_to_answer(provider, request, write_pipeline):
    """The answer is only knowable by reading a file, so a correct answer proves the tool loop works."""
    model = request.getfixturevalue(provider)
    p = write_pipeline("""
        name: secret
        steps:
          - id: plant
            tool: write_file
            args: {path: "vault/code.txt", content: "The access code is on the next line.\\n48213-K\\n"}
          - id: find
            instruction: >
              A file somewhere in the workspace contains an access code. Find it and report it
              exactly, plus the path of the file.
            tools: [list_files, read_file]
            output: {code: string, path: string}
        outputs:
          found: $find
    """)
    result = run_with(p, model)
    print(result.outputs)
    assert result.outputs["found"]["code"] == "48213-K"
    assert result.outputs["found"]["path"].endswith("vault/code.txt")
    assert any(e["event"] == "tool_call" and e.get("tool") == "read_file" for e in events(result))


def test_failed_check_makes_the_agent_revise(lmstudio_model, write_pipeline):
    p = write_pipeline("""
        name: revise
        steps:
          - id: fruits
            instruction: Name three fruits.
            output: [string]
            check:
              - expr: len($output) == 5
                message: the list must contain exactly 5 fruits
              - function: helpers.py:at_least_three_items
        outputs:
          fruits: $fruits
    """)
    result = run_with(p, lmstudio_model)
    print(result.outputs)
    assert len(result.outputs["fruits"]) == 5
    failed = [e for e in events(result) if e["event"] == "checks_failed"]
    print("check failures:", failed)
    assert failed, "the first answer (three fruits) should have failed the check"


def test_independent_reviewer_gates_the_answer(lmstudio_model, write_pipeline):
    p = write_pipeline("""
        name: review
        steps:
          - id: sentence
            instruction: Write one sentence about the Moon.
            output: string
            check:
              - review:
                  instruction: >
                    Approve only if the sentence explicitly mentions ocean tides. The sentence:
                    {{output}}
        outputs:
          sentence: $sentence
    """)
    result = run_with(p, lmstudio_model)
    print(result.outputs)
    assert "tide" in result.outputs["sentence"].lower()
    reviews = [e for e in events(result) if e["event"] == "review"]
    print(reviews)
    assert reviews and reviews[-1]["approved"] is True


def test_model_writes_a_pipeline_that_is_validated_and_run(lmstudio_model, write_pipeline):
    p = write_pipeline("""
        name: meta
        inputs:
          numbers: list[integer]
        steps:
          - id: design
            instruction: |
              Write an orchestrator pipeline in YAML. Syntax summary:
                name: <name>
                inputs: {numbers: "list[integer]"}
                steps:
                  - id: <identifier>
                    value: <expression>     # e.g. "sum($inputs.numbers)"; refer to earlier
                                            # steps as $<id> and to inputs as $inputs.<name>
                outputs: {<name>: <expression>}
              Expressions are Python-like: comprehensions such as "[x * x for x in $inputs.numbers]"
              and functions len, sum, min, max are allowed.
              The pipeline must take input `numbers` and have one output `answer` equal to the sum of
              the squares of the numbers. Use only `value` steps.
            output: {yaml: string}
            check:
              - function: helpers.py:pipeline_problems
          - id: execute
            pipeline: $design.yaml
            inputs: {numbers: $inputs.numbers}
        outputs:
          answer: $execute.answer
    """)
    result = run_with(p, lmstudio_model, {"numbers": [1, 2, 3, 4]})
    print(result.outputs)
    assert result.outputs["answer"] == 30
