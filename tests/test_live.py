"""Agent steps against real models.

Each test is skipped when its endpoint is unavailable (LM Studio not serving the test model, no API
key, or a rejected key). They print what the models answered so failures can be diagnosed.
"""

import asyncio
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
            check:
              - expr: >-
                  all([n in [p.name for p in $output.people]
                       for n in ["Ada Lovelace", "Grace Hopper", "Charles Babbage"]])
                message: list every person named in the text, by full name, including Charles Babbage
            max_attempts: 3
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


def test_truncated_reply_is_logged_and_the_retry_asks_for_brevity(anthropic_model, write_pipeline,
                                                                  monkeypatch):
    from orchestrator import RunFailed
    from orchestrator.agent import TRUNCATED_PROMPT
    from orchestrator.providers import AnthropicSession

    monkeypatch.setattr(AnthropicSession, "MAX_TOKENS", 30)  # far too few for the answer
    p = write_pipeline("""
        name: long
        steps:
          - id: essay
            instruction: Write a 300-word essay about lighthouses.
            output: {essay: string}
    """)
    with pytest.raises(RunFailed) as failed:
        run_with(p, anthropic_model)
    found = events(failed.value.run_dir)
    cut = [e for e in found if e["event"] == "truncated_output"]
    for e in cut:
        print(e["attempt"], e["output_tokens"], repr(e["text_start"][:80]))
    assert [e["attempt"] for e in cut] == [0, 1, 2]
    # each cut reply is recorded with its start, or (cut inside its thinking) says it has no text
    assert all(e["output_tokens"] == 30
               and (e["text_start"] or "while thinking, before any text" in e["error"]) for e in cut)
    transcript = next(e for e in found if e["event"] == "transcript")["messages"]
    notes = [m for m in transcript if m["role"] == "user" and m["content"] == TRUNCATED_PROMPT]
    assert len(notes) == 2  # one before each retry


@pytest.mark.parametrize("provider", ["anthropic_model", "openai_model", "lmstudio_vision_model"])
def test_view_image_lets_a_vision_model_read_an_image(provider, request, write_pipeline, tmp_path):
    """The number is only in the picture, so a correct answer proves the image reached the model."""
    from PIL import Image, ImageDraw, ImageFont

    model = request.getfixturevalue(provider)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    img = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(img).text((30, 50), "orchestrator 42", fill="black", font=ImageFont.load_default(80))
    img.save(workspace / "label.png")
    p = write_pipeline("""
        name: look
        steps:
          - id: read
            instruction: >
              The workspace has an image, label.png. Look at it and report the text it shows,
              exactly as written.
            tools: [view_image]
            output: {text: string}
        outputs:
          text: $read.text
    """)
    result = run(p, None, models={"*": model}, runs_dir=tmp_path / "runs", workspace=workspace, echo=None)
    print(result.outputs)
    assert "42" in result.outputs["text"]
    calls = [e for e in events(result) if e["event"] == "tool_call"]
    assert any(e["tool"] == "view_image" and not e["is_error"] for e in calls)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_agent_uses_an_mcp_servers_tool(provider, request, write_pipeline, tmp_path):
    """MCP tools reach models under names they accept (calc__add) with the server's own, non-strict
    schema; the tool call in the record proves the answer came through the server."""
    pytest.importorskip("mcp", reason="needs the 'mcp' extra")
    model = request.getfixturevalue(provider)
    (tmp_path / "mcp_echo_server.py").write_text(
        (request.config.rootpath / "tests" / "fixtures" / "mcp_echo_server.py").read_text())
    p = write_pipeline("""
        name: mcp-agent
        mcp:
          calc: {command: [python, mcp_echo_server.py]}
        steps:
          - id: total
            instruction: Use the add tool to add 48213 and 90457, then report the sum.
            tools: [calc.add]
            output: {sum: integer}
        outputs:
          sum: $total.sum
    """)
    result = run_with(p, model)
    print(result.outputs)
    assert result.outputs["sum"] == 138670
    calls = [e for e in events(result) if e["event"] == "tool_call"]
    print(calls)
    assert any(e["tool"] == "calc__add" and not e["is_error"] for e in calls)


def test_openai_responses_truncation_raises_truncated_output(openai_model, monkeypatch):
    """A real incomplete response (max_output_tokens reached) becomes TruncatedOutput, and nothing is
    added to the conversation. The 'failed' status cannot be provoked on demand, so it is not tested."""
    from orchestrator.providers import OpenAIResponsesSession, TruncatedOutput, open_session

    monkeypatch.setattr(OpenAIResponsesSession, "MAX_OUTPUT_TOKENS", 16)
    session = open_session(openai_model, "You are a writer.", [])
    session.add_user("Write a 300-word essay about lighthouses.")
    with pytest.raises(TruncatedOutput) as cut:
        asyncio.run(session.step(allow_tools=False, schema=None))
    print(cut.value, cut.value.usage)
    assert cut.value.usage.output_tokens >= 16
    assert [m.get("role") for m in session.items] == ["user"]
