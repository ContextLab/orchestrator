"""Prompt construction and answer parsing for agent steps (pure functions, no model)."""

from orchestrator.agent import AgentTask, build_prompt, output_schema, parse_answer
from orchestrator.placeholders import render
from orchestrator.types import parse_type


def test_render_fills_paths_and_reports_used_inputs():
    text, used = render("Check {{src.url}} (#{{i}}) against {{claims[1]}}.",
                        {"src": {"url": "https://x"}, "i": 3, "claims": ["a", "b"], "other": 1})
    assert text == "Check https://x (#3) against b."
    assert used == {"src", "i", "claims"}


def test_prompt_lists_unused_inputs_and_the_answer_structure():
    task = AgentTask(
        instruction="Summarize {{doc}}.",
        inputs={"doc": "text body", "style": {"tone": "dry"}},
        output=parse_type({"summary": "string", "points": ["string"]}),
        model="lmstudio:m",
    )
    prompt = build_prompt(task)
    print(prompt)
    assert "<task>\nSummarize text body.\n</task>" in prompt
    assert '<input name="style">' in prompt and '"tone": "dry"' in prompt
    assert '<input name="doc">' not in prompt  # already placed in the task text
    assert "summary: string" in prompt and "points: list[string]" in prompt


def test_non_object_outputs_are_wrapped_in_result():
    t = parse_type("list[integer]")
    assert output_schema(t)["required"] == ["result"]
    assert parse_answer('{"result": [1, 2]}', t) == ([1, 2], [])
    value, problems = parse_answer('[1, 2]', t)
    assert problems and "exactly one key, 'result'" in problems[0]


def test_parse_answer_tolerates_think_blocks_and_fences_but_not_bad_json():
    t = parse_type({"ok": "boolean"})
    assert parse_answer('<think>hmm</think>\n```json\n{"ok": true}\n```', t) == ({"ok": True}, [])
    value, problems = parse_answer('{"ok": "yes"}', t)
    assert value == {"ok": "yes"} and "is not of type 'boolean'" in problems[0]
    value, problems = parse_answer("ok: true", t)
    assert value is None and "not valid JSON" in problems[0]
