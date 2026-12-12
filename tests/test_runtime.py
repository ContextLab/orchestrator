"""Running pipelines made of deterministic steps (value, function, tool), so every result is exact.

These exercise the real runtime, real files and real subprocesses; no model is called.
"""

import json

import pytest

from orchestrator import PipelineError, RunFailed, run
from orchestrator.runlog import RunLog, load_completed


def run_quiet(pipeline, inputs=None, **kw):
    return run(pipeline, inputs, runs_dir=pipeline.base_dir / "runs", echo=None, **kw)


def test_sequence_for_each_value_function_and_outputs(write_pipeline):
    p = write_pipeline("""
        name: arithmetic
        inputs:
          numbers: list[integer]
        steps:
          - id: squares
            for_each: $inputs.numbers
            as: x
            max_parallel: 3
            steps:
              - id: sq
                function: helpers.py:square
                inputs: {x: $x}
                output: integer
          - id: summary
            function: helpers.py:total
            inputs: {values: $squares}
            output: {total: integer, count: integer}
          - id: doubled
            function: helpers.py:async_double
            inputs: {x: $summary.total}
        outputs:
          squares: $squares
          total: $summary.total
          doubled: $doubled
          big: "[s for s in $squares if s > 10]"
    """)
    result = run_quiet(p, {"numbers": [1, 2, 3, 4]})
    assert result.outputs == {"squares": [1, 4, 9, 16], "total": 30, "doubled": 60, "big": [16]}
    assert json.loads((result.run_dir / "outputs.json").read_text()) == result.outputs
    events = [json.loads(line)["event"] for line in (result.run_dir / "events.jsonl").open()]
    assert events[0] == "run_start" and events[-1] == "run_done"


def test_for_each_preserves_order_under_parallelism_and_index_is_available(write_pipeline):
    p = write_pipeline("""
        name: order
        steps:
          - id: tagged
            for_each: "list(range(20))"
            max_parallel: 8
            steps:
              - id: pause
                tool: shell
                args: {command: "=  'sleep 0.' + str((19 - $item) % 3) + ' && echo ' + str($item)"}
            collect: "{'item': $item, 'index': $index, 'echo': int(strip($pause.stdout))}"
        outputs:
          tagged: $tagged
    """)
    result = run_quiet(p)
    assert result.outputs["tagged"] == [{"item": i, "index": i, "echo": i} for i in range(20)]
    record = load_completed(result.run_dir)
    assert record["tagged[7]/pause"][1]["stdout"].strip() == "7"


def test_loop_until_with_previous_and_iteration(write_pipeline):
    p = write_pipeline("""
        name: counter
        steps:
          - id: count
            until: $tick >= 3
            max_iterations: 10
            steps:
              - id: tick
                function: helpers.py:bump
              - id: history
                value: "($previous.history if $previous else []) + [$iteration]"
        outputs:
          last: $count
    """)
    result = run_quiet(p)
    # the loop's result is the last body step's value
    assert result.outputs["last"] == [0, 1, 2]
    assert (result.workspace / "counter.txt").read_text() == "3"


def test_loop_exhaustion_fails_by_default_and_can_continue(write_pipeline):
    body = """
        name: never
        steps:
          - id: spin
            until: "False"
            max_iterations: 2
            {extra}
            steps:
              - id: n
                function: helpers.py:bump
        outputs:
          n: $spin
    """
    with pytest.raises(RunFailed, match="max_iterations=2"):
        run_quiet(write_pipeline(body.format(extra="")))
    result = run_quiet(write_pipeline(body.format(extra="on_exhausted: continue"), "p2.yaml"))
    assert result.outputs == {"n": 2}
    assert any("max_iterations" in w for w in result.warnings)


def test_parallel_block_when_and_on_error(write_pipeline):
    p = write_pipeline("""
        name: branches
        inputs:
          x: integer
        steps:
          - id: both
            parallel:
              - id: left
                function: helpers.py:square
                inputs: {x: $inputs.x}
              - id: right
                function: helpers.py:fail_on_negative
                inputs: {x: $inputs.x}
                on_error: "null"
          - id: only_if_positive
            when: $right is not None
            value: $right + $left
        outputs:
          left: $left
          right: $right
          combined: $only_if_positive
          both: $both
    """)
    ok = run_quiet(p, {"x": 3})
    assert ok.outputs == {"left": 9, "right": 3, "combined": 12, "both": {"left": 9, "right": 3}}
    neg = run_quiet(p, {"x": -2})
    assert neg.outputs["right"] is None and neg.outputs["combined"] is None
    assert any("negative input -2" in w for w in neg.warnings)


def test_failing_step_stops_the_run_and_names_the_step(write_pipeline):
    p = write_pipeline("""
        name: boom
        steps:
          - id: fine
            value: 1
          - id: bad
            function: helpers.py:fail_on_negative
            inputs: {x: -1}
          - id: never
            value: 2
    """)
    with pytest.raises(RunFailed) as info:
        run_quiet(p)
    assert info.value.step == "bad"
    assert "negative input -1" in str(info.value)
    events = [json.loads(line) for line in (info.value.run_dir / "events.jsonl").open()]
    assert events[-1]["event"] == "run_failed"
    assert not any(e.get("path") == "never" for e in events)


def test_function_output_type_is_enforced(write_pipeline):
    p = write_pipeline("""
        name: typed
        steps:
          - id: t
            function: helpers.py:total
            inputs: {values: [1, 2]}
            output: {total: string, count: integer}
    """)
    with pytest.raises(RunFailed, match="does not match its output type"):
        run_quiet(p)


def test_tool_steps_use_the_workspace_and_function_steps_receive_it(write_pipeline):
    p = write_pipeline("""
        name: files
        steps:
          - id: marker
            function: helpers.py:write_marker
            inputs: {name: hello}
          - id: write
            tool: write_file
            args: {path: "notes/a.txt", content: "line one"}
          - id: listing
            tool: list_files
            args: {path: "."}
          - id: shell
            tool: shell
            args: {command: "cat notes/a.txt hello.txt"}
        outputs:
          files: $listing.files
          out: $shell.stdout
    """)
    result = run_quiet(p)
    assert sorted(result.outputs["files"]) == ["hello.txt", "notes/a.txt"]
    assert result.outputs["out"] == "line onehello"


def test_inputs_are_checked_against_their_types(write_pipeline):
    p = write_pipeline("""
        name: inputs
        inputs:
          n: integer
          tag: {type: string, default: none}
        steps:
          - id: a
            value: $inputs.n
    """)
    with pytest.raises(PipelineError, match="missing input 'n'"):
        run_quiet(p, {})
    with pytest.raises(PipelineError, match="input 'n'"):
        run_quiet(p, {"n": "three"})
    with pytest.raises(PipelineError, match="unknown input 'm'"):
        run_quiet(p, {"n": 1, "m": 2})


def test_sub_pipeline_from_file_and_from_generated_yaml(write_pipeline, tmp_path):
    write_pipeline("""
        name: child
        inputs:
          x: integer
        steps:
          - id: sq
            function: helpers.py:square
            inputs: {x: $inputs.x}
        outputs:
          y: $sq
    """, "child.yaml")
    parent = write_pipeline("""
        name: parent
        steps:
          - id: from_file
            pipeline: child.yaml
            inputs: {x: 4}
          - id: text
            function: helpers.py:generated_pipeline
          - id: generated
            pipeline: $text
        outputs:
          y: $from_file.y
          answer: $generated.answer
    """)
    result = run_quiet(parent)
    assert result.outputs == {"y": 16, "answer": 42}


def test_generated_sub_pipeline_is_validated_before_running(write_pipeline):
    p = write_pipeline("""
        name: parent
        steps:
          - id: text
            function: helpers.py:generated_pipeline
            inputs: {broken: true}
          - id: generated
            pipeline: $text
    """)
    with pytest.raises(RunFailed, match="'\\$nope' is not available"):
        run_quiet(p)


def test_resume_reuses_finished_steps_and_reruns_the_rest(write_pipeline):
    p = write_pipeline("""
        name: resumable
        inputs:
          stop: boolean
        steps:
          - id: first
            function: helpers.py:bump
          - id: second
            function: helpers.py:fail_on_negative
            inputs: {x: "=-1 if $inputs.stop else 5"}
        outputs:
          first: $first
          second: $second
    """)
    with pytest.raises(RunFailed) as info:
        run_quiet(p, {"stop": True})
    run_dir = info.value.run_dir
    # The resumed run has a different input, so 'first' would run again only if its own inputs
    # changed; they did not, so the counter is not bumped a second time.
    with pytest.raises(PipelineError):
        run_quiet(p, {}, resume=run_dir)
    result = run(p, {"stop": False}, resume=run_dir, echo=None)
    assert result.outputs == {"first": 1, "second": 5}
    assert (run_dir / "workspace" / "counter.txt").read_text() == "1"
    reused = [json.loads(line) for line in (run_dir / "events.jsonl").open()]
    assert any(e.get("cached") and e["path"] == "first" for e in reused)


def test_custom_tool_from_python_function(write_pipeline):
    p = write_pipeline("""
        name: custom
        tools:
          word_count: helpers.py:word_count
        steps:
          - id: n
            tool: word_count
            args: {text: "one two three"}
        outputs:
          n: $n
    """)
    assert run_quiet(p).outputs == {"n": 3}


def test_bare_saved_tool_runs(write_pipeline, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "tools").mkdir(exist_ok=True)
    (tmp_path / "tools" / "shout.py").write_text(
        "def shout(text: str) -> str:\n    return text.upper()\n")
    p = write_pipeline("""
        name: saved
        steps:
          - id: s
            tool: shout
            args: {text: hi}
        outputs:
          s: $s
    """)
    assert run_quiet(p).outputs == {"s": "HI"}


def test_run_records_step_path_in_context(write_pipeline, tmp_path):
    (tmp_path / "ctxtool.py").write_text(
        "def where(context) -> str:\n"
        "    return f'{context.step_path}|{context.pipeline_name}|{context.run_id}'\n")
    p = write_pipeline("""
        name: identity
        tools:
          where: ctxtool.py:where
        steps:
          - id: first
            tool: where
          - id: second
            tool: where
        outputs:
          first: $first
          second: $second
    """)
    result = run_quiet(p)
    print(result.outputs)
    assert result.outputs == {
        "first": f"first|identity|{result.run_dir.name}",
        "second": f"second|identity|{result.run_dir.name}",
    }


def test_record_redacts_values_of_key_token_and_secret_variables(write_pipeline, tmp_path, monkeypatch):
    """A custom tool that echoes secrets: the run's result still has them, the record never does."""
    monkeypatch.setenv("ORCH_TEST_API_KEY", "sk-test-0123456789")
    monkeypatch.setenv("ORCH_TEST_SECRET", "hunter2hunter2")
    monkeypatch.setenv("ORCH_TEST_SHORT_TOKEN", "abc123")  # under 8 characters: left alone
    monkeypatch.setenv("ORCH_TEST_PLAIN", "plain-value-not-secret")  # not a secret's name
    (tmp_path / "echo.py").write_text(
        "import os\n\n"
        "def reveal(name: str) -> str:\n"
        "    return 'value=' + os.environ[name]\n")
    p = write_pipeline("""
        name: leaky
        tools:
          reveal: echo.py:reveal
        steps:
          - {id: key, tool: reveal, args: {name: ORCH_TEST_API_KEY}}
          - {id: secret, tool: reveal, args: {name: ORCH_TEST_SECRET}}
          - {id: short, tool: reveal, args: {name: ORCH_TEST_SHORT_TOKEN}}
          - {id: plain, tool: reveal, args: {name: ORCH_TEST_PLAIN}}
          - {id: exact, value: "$key"}
        outputs: {key: $key}
    """)
    result = run_quiet(p)
    assert result.outputs == {"key": "value=sk-test-0123456789"}
    record = (result.run_dir / "events.jsonl").read_text()
    print(record)
    assert "sk-test-0123456789" not in record and "hunter2hunter2" not in record
    assert "value=[redacted:ORCH_TEST_API_KEY]" in record
    assert "value=[redacted:ORCH_TEST_SECRET]" in record
    assert "value=abc123" in record and "value=plain-value-not-secret" in record


def test_transcripts_and_nested_values_are_redacted(tmp_path, monkeypatch):
    monkeypatch.setenv("ORCH_TEST_TOKEN", "tok-abcdefgh")
    with RunLog(tmp_path / "run", echo=None) as log:
        log.event("transcript", path="ask", messages=[
            {"role": "user", "content": "use tok-abcdefgh"},
            {"role": "assistant", "content": [{"type": "text", "text": "tok-abcdefgh"}]},
        ], where=tmp_path / "tok-abcdefgh")  # a Path, written with default=str
    record = json.loads((tmp_path / "run" / "events.jsonl").read_text())
    print(record)
    assert record["messages"] == [
        {"role": "user", "content": "use [redacted:ORCH_TEST_TOKEN]"},
        {"role": "assistant", "content": [{"type": "text", "text": "[redacted:ORCH_TEST_TOKEN]"}]},
    ]
    assert record["where"].endswith("/[redacted:ORCH_TEST_TOKEN]")


def test_resume_reruns_a_step_whose_recorded_output_was_redacted(write_pipeline, tmp_path, monkeypatch):
    """The record holds [redacted:NAME] in place of the step's real output, so resuming must run the
    step again rather than hand the placeholder to the steps after it."""
    monkeypatch.setenv("ORCH_TEST_RESUME_TOKEN", "tok-resume-0123456789")
    (tmp_path / "secret_tools.py").write_text(
        "import os\n"
        "from pathlib import Path\n\n"
        "def fetch(workspace: Path) -> str:\n"
        "    with (workspace / 'fetch-runs.txt').open('a') as f:\n"
        "        f.write('ran\\n')\n"
        "    return 'auth=' + os.environ['ORCH_TEST_RESUME_TOKEN']\n\n"
        "def use(value: str, stop: bool, workspace: Path) -> str:\n"
        "    with (workspace / 'seen.txt').open('a') as f:\n"
        "        f.write(value + '\\n')\n"
        "    if stop:\n"
        "        raise ValueError('stopped')\n"
        "    return 'used'\n")
    p = write_pipeline("""
        name: resume-secret
        inputs: {stop: boolean}
        tools:
          fetch: secret_tools.py:fetch
          use: secret_tools.py:use
        steps:
          - {id: got, tool: fetch, args: {}}
          - {id: used, tool: use, args: {value: $got, stop: $inputs.stop}}
        outputs: {used: $used}
    """)
    with pytest.raises(RunFailed) as info:
        run_quiet(p, {"stop": True})
    run_dir = info.value.run_dir
    record = (run_dir / "events.jsonl").read_text()
    assert "tok-resume-0123456789" not in record and "auth=[redacted:ORCH_TEST_RESUME_TOKEN]" in record
    result = run(p, {"stop": False}, resume=run_dir, echo=None)
    ws = run_dir / "workspace"
    print((ws / "seen.txt").read_text())
    assert result.outputs == {"used": "used"}
    assert (ws / "fetch-runs.txt").read_text() == "ran\nran\n", "the redacted step ran again"
    assert (ws / "seen.txt").read_text().splitlines() == ["auth=tok-resume-0123456789"] * 2, \
        "the later step got the real value both times, never the placeholder"
    events = [json.loads(line) for line in (run_dir / "events.jsonl").open()]
    assert not any(e.get("cached") and e["path"] == "got" for e in events)


def test_outputs_json_and_the_report_hide_secrets_as_the_record_does(write_pipeline, tmp_path, monkeypatch):
    monkeypatch.setenv("ORCH_TEST_REPORT_TOKEN", "tok-1234567890-secret")
    p = write_pipeline("""
        name: leak
        inputs:
          token: string
        steps:
          - {id: echo, value: $inputs.token}
        outputs:
          said: $echo
        """)
    result = run(p, {"token": "tok-1234567890-secret"}, runs_dir=tmp_path / "runs", echo=None)
    assert result.outputs["said"] == "tok-1234567890-secret"  # the caller still gets it
    for name in ("outputs.json", "report.md", "events.jsonl"):
        text = (result.run_dir / name).read_text()
        print(name, text[:600])
        assert "tok-1234567890-secret" not in text, name
    assert "[redacted:ORCH_TEST_REPORT_TOKEN]" in (result.run_dir / "outputs.json").read_text()
