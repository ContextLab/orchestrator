"""MCP servers listed under ``mcp:``: a real server (tests/fixtures/mcp_echo_server.py, built on the
official SDK) is started over stdio, or over streamable HTTP, and its tools are used by tool steps."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from orchestrator import PipelineError, RunFailed, run, validate
from orchestrator.drafting import yaml_problems
from orchestrator.spec import load_yaml_text, parse_pipeline
from orchestrator.validate import code_execution, problems

pytest.importorskip("mcp", reason="needs the 'mcp' extra")

FIXTURES = Path(__file__).parent / "fixtures"
SERVER = "mcp_echo_server.py"


@pytest.fixture
def mcp_pipeline(write_pipeline, tmp_path):
    """write_pipeline with the test server copied beside the pipeline (commands run in its folder)."""
    shutil.copy(FIXTURES / SERVER, tmp_path / SERVER)
    return write_pipeline


def started_problems(yaml_text: str, base_dir) -> list[str]:
    """Validation problems with the servers started (as `orchestrator validate` and runs do)."""
    try:
        validate(parse_pipeline(load_yaml_text(yaml_text), base_dir=base_dir), start_servers=True)
    except PipelineError as exc:
        return exc.problems
    return []


def run_quiet(pipeline, inputs=None):
    return run(pipeline, inputs, runs_dir=pipeline.base_dir / "runs", echo=None)


def server_processes() -> list[str]:
    """Running processes started as ``<python> mcp_echo_server.py`` (the stdio tests' copies)."""
    out = subprocess.run(["ps", "-ax", "-o", "pid=,command="], capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line.endswith(f" {SERVER}")]


def test_mcp_tool_step(mcp_pipeline, tmp_path):
    p = mcp_pipeline(f"""
        name: mcp-add
        mcp:
          calc: {{command: [python, {SERVER}]}}
        steps:
          - id: sum
            tool: calc.add
            args: {{a: 2, b: 3}}
          - id: hello
            tool: calc.greet
            args: {{name: Ada}}
        outputs:
          total: $sum.result
          sum: $sum
          hello: $hello
    """)
    result = run_quiet(p)
    print(result.outputs)
    assert result.outputs["total"] == 5
    assert result.outputs["sum"] == {"result": 5}  # structuredContent, as the server sent it
    assert result.outputs["hello"] == "Hello, Ada!"  # text content; the optional argument defaulted
    calls = [json.loads(line) for line in (result.run_dir / "events.jsonl").open()]
    assert [e["tool"] for e in calls if e["event"] == "tool_call"] == ["calc.add", "calc.greet"]
    assert server_processes() == [], "the server must be closed when the run ends"


def test_mcp_unknown_tool_is_validation_error(mcp_pipeline):
    with pytest.raises(PipelineError) as exc:
        validate(start_servers=True, pipeline=mcp_pipeline(f"""
            name: mcp-unknown
            mcp:
              calc: {{command: [python, {SERVER}]}}
            steps:
              - id: diff
                tool: calc.subtract
                args: {{a: 2, b: 3}}
        """))
    print(exc.value)
    assert "step 'diff': MCP server 'calc' has no tool 'subtract' (its tools: add, getenv, greet)" \
        in exc.value.problems


def test_mcp_wrong_args_are_validation_errors(mcp_pipeline):
    with pytest.raises(PipelineError) as exc:
        validate(start_servers=True, pipeline=mcp_pipeline(f"""
            name: mcp-args
            mcp:
              calc: {{command: [python, {SERVER}]}}
            steps:
              - id: sum
                tool: calc.add
                args: {{a: 2, c: 3}}
              - id: hello
                tool: calc.greet
                args: {{punctuation: "?"}}
        """))
    print(exc.value)
    assert "step 'sum': tool 'calc.add' needs args: b" in exc.value.problems
    assert "step 'sum': tool 'calc.add' has no args: c" in exc.value.problems
    assert "step 'hello': tool 'calc.greet' needs args: name" in exc.value.problems


def test_server_that_fails_to_start_is_a_validation_problem_with_its_stderr(tmp_path):
    yaml_text = """
        name: broken
        mcp:
          bad:
            command:
              - python
              - -c
              - "import sys; print('bad config: no token given', file=sys.stderr); sys.exit(3)"
          missing: {command: [no-such-mcp-server-program]}
        steps:
          - {id: x, tool: bad.anything, args: {}}
    """
    found = started_problems(yaml_text, tmp_path)
    print("\n".join(found))
    assert len(found) == 2, "a failed server is reported once, not again for each of its tools"
    assert found[0].startswith("mcp.bad: MCP server 'bad' did not start: ")
    assert "bad config: no token given" in found[0]
    assert found[1].startswith("mcp.missing: MCP server 'missing' did not start: FileNotFoundError")


def test_env_values_take_dollar_names_from_the_environment(mcp_pipeline, monkeypatch):
    monkeypatch.setenv("ORCH_TEST_MCP_TOKEN", "s3cret-value-123")
    p = mcp_pipeline(f"""
        name: mcp-env
        mcp:
          calc:
            command: [python, {SERVER}]
            env: {{TOKEN: "Bearer $ORCH_TEST_MCP_TOKEN", PLAIN: "x$$y"}}
        steps:
          - {{id: token, tool: calc.getenv, args: {{name: TOKEN}}}}
          - {{id: plain, tool: calc.getenv, args: {{name: PLAIN}}}}
          - {{id: home, tool: calc.getenv, args: {{name: ORCH_TEST_MCP_TOKEN}}}}
        outputs: {{token: $token.result, plain: $plain.result, inherited: $home.result}}
    """)
    result = run_quiet(p)
    print(result.outputs)
    assert result.outputs == {"token": "Bearer s3cret-value-123", "plain": "x$y",
                              "inherited": ""}, "only env: and the SDK's safe defaults reach the server"
    record = (result.run_dir / "events.jsonl").read_text()
    assert "s3cret-value-123" not in record, "values of *_TOKEN variables are redacted in the record"
    assert "Bearer [redacted:ORCH_TEST_MCP_TOKEN]" in record


def test_env_naming_an_unset_variable_is_a_problem_that_does_not_show_values(tmp_path, monkeypatch):
    monkeypatch.delenv("ORCH_TEST_MCP_UNSET", raising=False)
    found = started_problems(f"""
        name: mcp-env
        mcp:
          calc:
            command: [python, {FIXTURES / SERVER}]
            env: {{A: "$ORCH_TEST_MCP_UNSET"}}
        steps:
          - {{id: x, tool: calc.add, args: {{a: 1, b: 2}}}}
    """, tmp_path)
    print(found)
    assert found == ["mcp.calc: MCP server 'calc': env A uses $ORCH_TEST_MCP_UNSET, which is not set"]


def test_tool_error_from_the_server_fails_the_step_with_its_message(mcp_pipeline, tmp_path):
    p = mcp_pipeline(f"""
        name: mcp-error
        mcp:
          calc: {{command: [python, {SERVER}]}}
        steps:
          - id: sum
            tool: calc.add
            args: {{a: not-a-number, b: 3}}
          - id: never
            value: 1
    """)
    with pytest.raises(RunFailed) as exc:
        run_quiet(p)
    print(exc.value)
    assert exc.value.step == "sum"
    assert "ToolError: Error executing tool add" in str(exc.value)
    assert "valid integer" in str(exc.value)
    assert server_processes() == [], "a failed run must not leave the server running"


def test_sub_pipeline_opens_its_own_servers(mcp_pipeline, tmp_path):
    mcp_pipeline(f"""
        name: child
        mcp:
          calc: {{command: [python, {SERVER}]}}
        inputs: {{n: integer}}
        steps:
          - {{id: twice, tool: calc.add, args: {{a: $inputs.n, b: $inputs.n}}}}
        outputs: {{value: $twice.result}}
    """, name="child.yaml")
    p = mcp_pipeline("""
        name: parent
        steps:
          - {id: sub, pipeline: child.yaml, inputs: {n: 21}}
        outputs: {answer: $sub.value}
    """)
    assert run_quiet(p).outputs == {"answer": 42}
    assert server_processes() == []


def test_stdio_servers_count_as_code_and_generated_pipelines_may_not_start_them(mcp_pipeline):
    child = f"""
name: gen
mcp:
  calc: {{command: [python, {SERVER}]}}
steps:
  - {{id: sum, tool: calc.add, args: {{a: 1, b: 2}}}}
"""
    parsed = parse_pipeline(load_yaml_text(child))
    print(code_execution(parsed))
    assert code_execution(parsed) == [f"MCP server 'calc' (command python {SERVER})",
                                      "step 'sum' (tool calc.add)"]
    remote = parse_pipeline(load_yaml_text("""
name: remote
mcp:
  search: {url: "http://127.0.0.1:9/mcp"}
steps:
  - {id: v, value: 1}
"""))
    assert code_execution(remote) == ["MCP server 'search' (url http://127.0.0.1:9/mcp)"], \
        "a URL server counts as code even when no step uses it"
    p = mcp_pipeline("""
        name: runs-generated
        inputs: {text: string}
        steps:
          - {id: sub, pipeline: $inputs.text}
    """)
    with pytest.raises(RunFailed) as exc:
        run_quiet(p, {"text": child})
    print(exc.value)
    assert "a pipeline written during the run may not run code" in str(exc.value)
    assert "MCP server 'calc'" in str(exc.value)


def test_mcp_server_definitions_are_checked_when_parsing(write_pipeline):
    cases = {
        "calc: {command: [python, x.py], url: 'http://localhost:1/mcp'}":
            "mcp.calc: an MCP server needs exactly one of 'command' (a list) or 'url'",
        "calc: {}": "mcp.calc: an MCP server needs exactly one of 'command' (a list) or 'url'",
        "calc: {command: []}": "mcp.calc: 'command' needs at least the program to run",
        "calc: {url: 'http://localhost:1/mcp', env: {A: b}}":
            "mcp.calc: 'env' applies only to servers started with 'command'",
        "my.calc: {command: [python]}": "mcp: server names must be identifiers (letters, digits, _), "
                                        "not 'my.calc'",
    }
    for servers, expected in cases.items():
        with pytest.raises(PipelineError) as exc:
            write_pipeline(f"""
                name: bad-mcp
                mcp:
                  {servers}
                steps:
                  - {{id: v, value: 1}}
            """)
        print(exc.value)
        assert exc.value.problems == [expected], servers


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_url_server_over_streamable_http(write_pipeline):
    port = _free_port()
    server = subprocess.Popen([sys.executable, str(FIXTURES / SERVER), "http", str(port)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        p = write_pipeline(f"""
            name: mcp-http
            mcp:
              calc: {{url: "http://127.0.0.1:{port}/mcp"}}
            steps:
              - {{id: sum, tool: calc.add, args: {{a: 40, b: 2}}}}
            outputs: {{total: $sum.result}}
        """)
        assert run_quiet(p).outputs == {"total": 42}
    finally:
        server.terminate()
        server.wait(10)


def test_server_that_does_not_answer_in_time_is_a_problem(tmp_path, monkeypatch):
    from orchestrator import mcp_client

    monkeypatch.setattr(mcp_client, "START_TIMEOUT", 1.0)  # the real limit is 20 s
    started = time.time()
    found = started_problems("""
        name: slow
        mcp:
          slow:
            command:
              - python
              - -c
              - "import sys, time; print('warming up', file=sys.stderr, flush=True); time.sleep(60)"
        steps:
          - {id: x, tool: slow.anything, args: {}}
    """, tmp_path)
    print(found, f"{time.time() - started:.1f}s")
    assert len(found) == 1
    assert found[0].startswith("mcp.slow: MCP server 'slow' did not start and list its tools within 1 s")
    assert "warming up" in found[0]
    assert time.time() - started < 10, "the server must be stopped, not waited for"


def test_checking_model_written_yaml_starts_no_server(tmp_path):
    """problems() and drafting's yaml_problems never start servers: the command below would create
    the marker file if it ran. Tools are then checked by server name only."""
    marker = tmp_path / "server-ran"
    command = f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')"
    yaml_text = f"""
name: drafted
mcp:
  calc:
    command: [python, -c, "{command}"]
steps:
  - {{id: sum, tool: calc.whatever, args: {{a: 1}}}}
  - {{id: other, tool: nosuch.tool, args: {{}}}}
"""
    found = yaml_problems({"yaml": yaml_text, "helpers": ""})
    print(found)
    assert not marker.exists(), "validating model-written YAML must not start its MCP servers"
    assert len(found) == 1 and found[0].startswith("step 'other': unknown tool 'nosuch.tool'")
    assert [x[:40] for x in problems(yaml_text, base_dir=tmp_path)] == [found[0][:40]]
    assert not marker.exists()
    started_problems(yaml_text, tmp_path)  # the same YAML validated with servers started does run it
    assert marker.read_text() == "ran", "the marker command works, so its absence above is meaningful"


def test_tools_with_the_same_model_facing_name_are_a_validation_error(mcp_pipeline, tmp_path):
    (tmp_path / "mine.py").write_text("def add(a: int) -> int:\n    return a\n")
    long_a, long_b = "s" * 64 + "a", "s" * 64 + "b"  # names for models are cut to 64 characters
    found = started_problems(f"""
name: clashes
tools:
  calc__add: mine.py:add
mcp:
  calc: {{command: [python, {SERVER}]}}
  {long_a}: {{command: [python, {SERVER}]}}
  {long_b}: {{command: [python, {SERVER}]}}
steps:
  - {{id: v, value: 1}}
""", tmp_path)
    print("\n".join(found))
    assert ("mcp.calc: 'calc.add' and the tool 'calc__add' have the same name for models "
            "('calc__add'); rename one") in found
    clashes = [p for p in found if p.startswith(f"mcp.{long_b}: '{long_b}.")]
    assert len(clashes) == 3, "each of the second long server's tools clashes with the first's"
    assert f"'{long_b}.add' and '{long_a}.add' have the same name for models ('{'s' * 64}')" in clashes[0]


BAD_SERVER = "mcp_misbehaving_server.py"


def test_a_server_that_prints_an_env_secret_and_dies_never_shows_it(write_pipeline, tmp_path, monkeypatch):
    """What env: takes from the environment is secret: the server's stderr tail in the error, the run
    record and the console show [redacted:ORCH_TEST_PASS_SOURCE] (a name not ending in _KEY, _TOKEN
    or _SECRET, so only registering it hides it)."""
    import io

    shutil.copy(FIXTURES / BAD_SERVER, tmp_path / BAD_SERVER)
    monkeypatch.setenv("ORCH_TEST_PASS_SOURCE", "hunter2-correct-horse")
    p = write_pipeline(f"""
        name: mcp-leak
        mcp:
          bad:
            command: [python, {BAD_SERVER}]
            env: {{API_PASS: "$ORCH_TEST_PASS_SOURCE"}}
        steps:
          - {{id: boom, tool: bad.crash, args: {{name: API_PASS}}}}
    """)
    console = io.StringIO()
    with pytest.raises(RunFailed) as exc:
        run(p, runs_dir=p.base_dir / "runs", echo=console)
    message = str(exc.value)
    print(message, console.getvalue(), sep="\n---\n")
    assert "debug: API_PASS=[redacted:ORCH_TEST_PASS_SOURCE]" in message
    assert "hunter2-correct-horse" not in message
    assert "hunter2-correct-horse" not in console.getvalue()
    record = next((p.base_dir / "runs").glob("*/events.jsonl")).read_text()
    assert "hunter2-correct-horse" not in record


def test_a_tool_call_that_never_answers_times_out(tmp_path):
    """The SDK waits forever by default: a call gets the step's (fixed) time limit."""
    import asyncio

    from orchestrator.mcp_client import open_mcp_tools
    from orchestrator.spec import McpServer
    from orchestrator.tools import ToolContext, ToolError

    shutil.copy(FIXTURES / BAD_SERVER, tmp_path / BAD_SERVER)

    async def scenario():
        async with open_mcp_tools({"bad": McpServer(command=["python", BAD_SERVER])}, tmp_path) as tools:
            ctx = ToolContext(tmp_path, shell_timeout=2)
            assert await tools["bad.sleep"].fn(ctx, seconds=0.1) == {"result": "woke"}
            began = time.monotonic()
            with pytest.raises(ToolError) as exc:
                await tools["bad.sleep"].fn(ctx, seconds=60)
            return str(exc.value), time.monotonic() - began

    message, took = asyncio.run(scenario())
    print(message, f"{took:.1f} s")
    assert message.startswith("bad.sleep did not answer within 2 s")
    assert took < 10


def test_a_secret_cut_by_the_stderr_tail_is_still_hidden(write_pipeline, tmp_path, monkeypatch):
    """The tail is the last 2000 characters: a secret printed just before that point must not show
    its end, so the text is redacted before it is cut."""
    shutil.copy(FIXTURES / BAD_SERVER, tmp_path / BAD_SERVER)
    secret = "hunter2-correct-horse-battery"
    monkeypatch.setenv("ORCH_TEST_PASS_SOURCE", secret)
    p = write_pipeline(f"""
        name: mcp-cut
        mcp:
          bad:
            command: [python, {BAD_SERVER}]
            env: {{API_PASS: "$ORCH_TEST_PASS_SOURCE"}}
        steps:
          - {{id: boom, tool: bad.crash, args: {{name: API_PASS, padding: 1990}}}}
    """)
    with pytest.raises(RunFailed) as exc:
        run_quiet(p)
    message = str(exc.value)
    print(message[:400])
    assert "server stderr" in message
    assert secret[-10:] not in message and "battery" not in message


def test_env_values_from_ordinary_variables_are_not_hidden(mcp_pipeline, monkeypatch, tmp_path):
    """$HOME and the like are not secrets: hiding them would turn every home path in the record into
    [redacted:HOME] and stop resume from reusing steps."""
    monkeypatch.setenv("HOME", str(tmp_path / "home-folder-of-the-test"))
    p = mcp_pipeline(f"""
        name: mcp-home
        mcp:
          calc:
            command: [python, {SERVER}]
            env: {{LIB: "$HOME/lib"}}
        steps:
          - {{id: lib, tool: calc.getenv, args: {{name: LIB}}}}
        outputs: {{lib: $lib.result}}
    """)
    result = run_quiet(p)
    record = (result.run_dir / "events.jsonl").read_text()
    print(record[-600:])
    assert result.outputs == {"lib": f"{tmp_path}/home-folder-of-the-test/lib"}
    assert "[redacted:HOME]" not in record and "home-folder-of-the-test/lib" in record
    assert '"fingerprint"' in record, "a step whose output was not redacted can be reused on resume"
