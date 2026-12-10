"""Edge cases in control flow, failure handling, resume and isolation (found in code review).

Every test runs the real runtime with deterministic steps; no model is called.
"""

import time

import pytest

from orchestrator import PipelineError, RunFailed, run, validate


def run_quiet(pipeline, inputs=None, **kw):
    return run(pipeline, inputs, runs_dir=pipeline.base_dir / "runs", echo=None, **kw)


def test_skipped_or_nulled_parallel_block_leaves_its_children_null(write_pipeline):
    p = write_pipeline("""
        name: t
        steps:
          - id: both
            when: "False"
            parallel:
              - {id: a, function: helpers.py:square, inputs: {x: 2}, output: integer}
              - {id: b, function: helpers.py:square, inputs: {x: 3}, output: integer}
          - id: broken
            on_error: "null"
            parallel:
              - {id: c, value: "1 // 0"}
        outputs:
          a: $a
          both: $both
          c: $c
    """)
    types = validate(p)
    assert types["a"].optional, "a child of a skippable block must be typed optional"
    assert run_quiet(p).outputs == {"a": None, "both": None, "c": None}


def test_resume_reruns_a_value_step_whose_references_changed(write_pipeline, tmp_path):
    p = write_pipeline("""
        name: t
        inputs: {n: integer}
        steps:
          - {id: x, value: $inputs.n * 2}
        outputs: {x: $x}
    """)
    first = run_quiet(p, {"n": 1})
    assert first.outputs == {"x": 2}
    again = run_quiet(p, {"n": 50}, resume=first.run_dir)
    print(again.outputs)
    assert again.outputs == {"x": 100}
    same = run_quiet(p, {"n": 50}, resume=first.run_dir)
    assert same.outputs == {"x": 100}


def test_unexpected_exceptions_in_a_tool_step_respect_on_error(write_pipeline, tmp_path):
    p = write_pipeline("""
        name: t
        steps:
          - id: write_dir
            on_error: "null"
            tool: write_file
            args: {path: ".", content: "x"}
          - id: write_dir_again
            tool: write_file
            args: {path: ".", content: "x"}
    """)
    with pytest.raises(RunFailed) as info:
        run_quiet(p, workspace=tmp_path / "ws")
    print(info.value)
    assert info.value.step == "write_dir_again"


def test_placeholder_on_a_missing_field_fails_the_step_cleanly(write_pipeline):
    p = write_pipeline("""
        name: t
        models: {default: "lmstudio:unused"}
        steps:
          - id: data
            value: "{'a': 1}"
          - id: ask
            instruction: "Use {{d.missing}}"
            inputs: {d: $data}
            on_error: "null"
        outputs: {ask: $ask}
    """)
    result = run_quiet(p)  # fails while building the prompt, before any model call
    assert result.outputs == {"ask": None}
    assert "has no 'missing'" in result.warnings[0]


def test_cancelled_shell_step_does_not_leave_its_process_running(write_pipeline, tmp_path):
    p = write_pipeline("""
        name: t
        steps:
          - id: par
            parallel:
              - id: slow
                tool: shell
                args: {command: "sleep 2; touch still_ran"}
              - id: boom
                function: helpers.py:fail_after
                inputs: {delay: 0.3}
    """)
    ws = tmp_path / "ws"
    with pytest.raises(RunFailed, match="deliberate failure"):
        run_quiet(p, workspace=ws)
    time.sleep(3)
    assert not (ws / "still_ran").exists(), "the shell process kept running after cancellation"


def test_negative_index_is_typed_as_the_element(write_pipeline):
    p = write_pipeline("""
        name: t
        inputs:
          items: [{x: string}]
        steps:
          - id: last
            value: $inputs.items[-1]
          - id: name
            value: $last.x
        outputs: {name: $name}
    """)
    assert validate(p)["last"].fields  # the element type, not the whole list
    assert run_quiet(p, {"items": [{"x": "first"}, {"x": "last"}]}).outputs == {"name": "last"}


def test_values_are_isolated_between_steps(write_pipeline):
    p = write_pipeline("""
        name: t
        steps:
          - {id: xs, value: "[1, 2]"}
          - id: par
            parallel:
              - {id: a, function: helpers.py:append_in_place, inputs: {values: $xs}}
              - {id: b, function: helpers.py:append_in_place, inputs: {values: $xs}}
        outputs: {xs: $xs, a: $a, b: $b}
    """)
    assert run_quiet(p).outputs == {"xs": [1, 2], "a": 3, "b": 3}


def test_recursive_sub_pipeline_is_a_validation_error(write_pipeline):
    p = write_pipeline("""
        name: rec
        inputs: {n: integer}
        steps:
          - id: again
            when: $inputs.n > 0
            pipeline: pipeline.yaml
            inputs: {n: $inputs.n - 1}
    """)
    with pytest.raises(PipelineError, match="runs itself"):
        validate(p)


GENERATED = {
    "function step": "  - {id: x, function: 'subprocess:getoutput', inputs: {cmd: echo hi}}",
    "shell tool step": "  - {id: x, tool: shell, args: {command: echo hi}}",
    "agent with run_python": "  - {id: x, instruction: hi, tools: [run_python]}",
    "file sub-pipeline that runs code": "  - {id: x, pipeline: runs_code.yaml}",
    "file sub-pipeline that does not exist yet": "  - {id: x, pipeline: written_later.yaml}",
}


@pytest.mark.parametrize("body", GENERATED.values(), ids=GENERATED.keys())
def test_pipeline_written_during_a_run_may_not_run_code(write_pipeline, body):
    write_pipeline("""
        name: runs_code
        steps:
          - {id: s, tool: shell, args: {command: echo hi}}
    """, name="runs_code.yaml")
    p = write_pipeline("""
        name: t
        inputs: {yaml: string}
        models: {default: "lmstudio:unused"}
        steps:
          - id: go
            pipeline: $inputs.yaml
    """)
    with pytest.raises(RunFailed, match="may not run code") as info:
        run_quiet(p, {"yaml": f"name: g\nmodels: {{default: 'lmstudio:unused'}}\nsteps:\n{body}\n"})
    print(info.value)


def test_sub_pipeline_keeps_its_own_default_model(write_pipeline, tmp_path, monkeypatch):
    write_pipeline("""
        name: child
        models: {default: "closed:child-model"}
        steps:
          - {id: ask, instruction: hi}
    """, name="child.yaml")
    p = write_pipeline("""
        name: parent
        models: {default: "closed:parent-model"}
        steps:
          - {id: s, pipeline: child.yaml}
    """)
    # A provider on a closed port: the call fails at once, and the error names the model it used.
    providers = tmp_path / "providers.yaml"
    providers.write_text("closed: {base_url: 'http://127.0.0.1:9/v1'}\n")
    monkeypatch.setenv("ORCHESTRATOR_PROVIDERS", str(providers))
    with pytest.raises(RunFailed) as info:
        run_quiet(p)
    print(info.value)
    assert "child-model" in str(info.value) and "parent-model" not in str(info.value)


def test_errors_expose_why_a_nulled_step_failed_and_clear_after_success(write_pipeline):
    p = write_pipeline("""
        name: t
        inputs: {divisors: 'list[integer]'}
        steps:
          - id: tries
            for_each: $inputs.divisors
            as: d
            steps:
              - {id: div, value: 10 // $d, on_error: "null"}
              - {id: why, value: $errors.div}
        outputs: {tries: $tries}
    """)
    tries = run_quiet(p, {"divisors": [0, 5]}).outputs["tries"]
    print(tries)
    assert "ZeroDivisionError" in tries[0]
    assert tries[1] is None


def test_errors_only_has_steps_that_can_be_nulled(write_pipeline):
    p = write_pipeline("""
        name: t
        steps:
          - {id: a, value: "1"}
          - {id: why, value: $errors.a}
    """)
    with pytest.raises(PipelineError, match="errors"):
        validate(p)


def test_function_checks_receive_the_workspace(write_pipeline, tmp_path):
    import asyncio

    from orchestrator.agent import AgentEnv, run_checks
    from orchestrator.providers import UsageTotals
    from orchestrator.runlog import RunLog
    from orchestrator.tools import BUILTIN_TOOLS, ToolContext

    p = write_pipeline("""
        name: t
        models: {default: "lmstudio:unused"}
        steps:
          - id: name
            instruction: Name a file.
            check:
              - function: helpers.py:marker_exists
    """)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "present.txt").write_text("x")
    env = AgentEnv(lambda m: m, dict(BUILTIN_TOOLS), ToolContext(ws), RunLog(tmp_path / "run", echo=None),
                   UsageTotals(), p.base_dir, None)
    step = p.steps[0]
    assert asyncio.run(run_checks(env, step, "present.txt", {}, "m", "name", 0)) == []
    assert asyncio.run(run_checks(env, step, "absent.txt", {}, "m", "name", 0)) == [
        "absent.txt does not exist in the workspace"]


def test_literal_inputs_to_a_sub_pipeline_file_are_type_checked(write_pipeline):
    write_pipeline("""
        name: child
        inputs: {xs: 'list[integer]'}
        steps:
          - {id: n, value: len($inputs.xs)}
        outputs: {n: $n}
    """, name="child.yaml")
    p = write_pipeline("""
        name: parent
        steps:
          - id: s
            pipeline: child.yaml
            inputs: {xs: "[1, 2]"}     # a plain string: the '=' that makes it an expression is missing
    """)
    with pytest.raises(PipelineError, match=r"inputs\.xs") as info:
        validate(p)
    print(info.value)
