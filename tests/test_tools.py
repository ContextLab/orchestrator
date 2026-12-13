"""Built-in tools, run for real against a temporary workspace (and the network where marked)."""

import asyncio
import time
from dataclasses import replace
from typing import TypedDict

import pytest

from orchestrator.tools import BUILTIN_TOOLS, ToolContext, ToolError, tool_from_function
from orchestrator.types import INTEGER, STRING, obj


def call(ctx, name, **args):
    return asyncio.run(BUILTIN_TOOLS[name].fn(ctx, **args))


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(tmp_path, shell_timeout=5)


def test_write_read_edit_list(ctx):
    call(ctx, "write_file", path="pkg/mod.py", content="x = 1\ny = 2\n")
    assert call(ctx, "read_file", path="pkg/mod.py")["content"] == "x = 1\ny = 2\n"
    call(ctx, "edit_file", path="pkg/mod.py", old="y = 2", new="y = 3")
    assert (ctx.workspace / "pkg/mod.py").read_text() == "x = 1\ny = 3\n"
    assert call(ctx, "list_files", path=".") == {"files": ["pkg/mod.py"], "truncated": False}


def test_edit_requires_exactly_one_match(ctx):
    call(ctx, "write_file", path="a.txt", content="aa aa")
    with pytest.raises(ToolError, match="occurs 2 times"):
        call(ctx, "edit_file", path="a.txt", old="aa", new="b")


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", "a/../../x"])
def test_paths_cannot_escape_the_workspace(ctx, path):
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "read_file", path=path)
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "write_file", path=path, content="x")


def test_shell_runs_in_workspace_and_reports_exit_code(ctx):
    (ctx.workspace / "f.txt").write_text("hi")
    result = call(ctx, "shell", command="cat f.txt; echo err >&2; exit 3")
    assert result == {"exit_code": 3, "stdout": "hi", "stderr": "err\n", "timed_out": False}


def test_shell_timeout_kills_the_whole_process_group(ctx):
    ctx.shell_timeout = 1
    started = time.time()
    result = call(ctx, "shell", command="sleep 30 & sleep 30; echo never")
    assert result["timed_out"] and result["exit_code"] == -1
    assert time.time() - started < 5


def test_run_python_uses_stdin_source(ctx):
    result = call(ctx, "run_python", code="import sys\nprint(sum(range(10)))\nprint(sys.argv)")
    assert result["exit_code"] == 0
    assert result["stdout"].splitlines()[0] == "45"


def test_long_output_is_truncated_in_the_middle(ctx):
    result = call(ctx, "run_python", code="print('a' * 30000 + 'END')")
    assert "characters omitted" in result["stdout"]
    assert result["stdout"].rstrip().endswith("END")


def test_custom_tool_schema_from_annotations():
    def lookup(name: str, limit: int, tags: list[str], note: str | None) -> dict:
        """Look something up."""
        return {}

    spec = tool_from_function("lookup", lookup)
    assert spec.description == "Look something up."
    props = spec.parameters["properties"]
    assert props["limit"] == {"type": "integer"}
    assert props["tags"] == {"type": "array", "items": {"type": "string"}}
    assert props["note"] == {"type": ["string", "null"]}
    assert spec.parameters["required"] == ["name", "limit", "tags", "note"]

    def untyped(x):
        return x

    with pytest.raises(TypeError, match="needs a type annotation"):
        tool_from_function("untyped", untyped)


def test_parameters_with_defaults_take_null(ctx):
    def count(path: str, encoding: str = "utf-8", limit: int | None = 5) -> dict:
        """Count."""
        return {"path": path, "encoding": encoding, "limit": limit}

    spec = tool_from_function("count", count)
    props = spec.parameters["properties"]
    print(props)
    assert props["encoding"] == {"type": ["string", "null"]}
    assert props["limit"] == {"type": ["integer", "null"]}
    assert spec.parameters["required"] == ["path", "encoding", "limit"]  # strict: a model passes every one
    assert spec.optional == {"encoding", "limit"}
    got = asyncio.run(spec.fn(ctx, path="a.txt", encoding=None, limit=None))
    print(got)
    assert got == {"path": "a.txt", "encoding": "utf-8", "limit": 5}  # null means the default
    assert asyncio.run(spec.fn(ctx, path="a.txt", encoding="latin-1", limit=2))["limit"] == 2


def test_context_param_hidden_and_passed(ctx):
    def f(x: int, context: ToolContext) -> dict:
        return {"x": x, "workspace": str(context.workspace)}

    spec = tool_from_function("f", f)
    assert list(spec.parameters["properties"]) == ["x"]
    assert spec.parameters["required"] == ["x"]
    assert asyncio.run(spec.fn(ctx, x=2)) == {"x": 2, "workspace": str(ctx.workspace)}


def test_typed_dict_return_becomes_result_type():
    class R(TypedDict):
        n: int
        s: str

    def f() -> R:
        return {"n": 1, "s": "a"}

    assert tool_from_function("f", f).result_type == obj(n=INTEGER, s=STRING)


def test_result_type_and_description_overrides():
    def f() -> dict:
        """Docstring."""
        return {}

    spec = tool_from_function("f", f, result_type=INTEGER, description="Given.")
    assert (spec.result_type, spec.description) == (INTEGER, "Given.")


def test_per_step_context_shares_mutable_state(ctx, tmp_path):
    step_ctx = replace(ctx, step_path="a/b")
    assert step_ctx.step_path == "a/b" and ctx.step_path == ""
    assert step_ctx.processes is ctx.processes
    assert step_ctx.attach_images is ctx.attach_images


def test_close_kills_background_processes(ctx):
    async def scenario():
        proc = await asyncio.create_subprocess_exec("sleep", "60", start_new_session=True)
        ctx.processes["sleeper"] = proc
        assert proc.returncode is None
        await ctx.close()
        return proc

    proc = asyncio.run(scenario())
    assert proc.returncode is not None
    assert ctx.processes == {}


def test_close_kills_process_without_its_own_session(ctx):
    async def scenario():
        proc = await asyncio.create_subprocess_exec("sleep", "60")  # no start_new_session
        ctx.processes["plain"] = proc
        start = time.time()
        await ctx.close()
        return proc, time.time() - start

    proc, seconds = asyncio.run(scenario())
    print(proc.returncode, seconds)
    assert proc.returncode is not None
    assert seconds < 5


def test_kill_process_group_takes_a_leader_that_has_exited_but_is_not_reaped():
    """report_pdf's pandoc can exit just as its time runs out: on macOS, os.killpg on a group whose
    leader is a zombie raises PermissionError. The shared helper (run_process uses it, for report_pdf too)
    must not raise, for a group leader and for a process that leads no group. ps shows a zombie as
    ``Z`` on macOS and as ``Z`` plus flags on Linux (``Zs`` for a session leader)."""
    import subprocess

    from orchestrator.tools.core import kill_process_group

    for own_session in (True, False):
        proc = subprocess.Popen(["true"], start_new_session=own_session)
        deadline = time.time() + 5
        while not subprocess.run(["ps", "-o", "stat=", "-p", str(proc.pid)], capture_output=True,
                             text=True).stdout.startswith("Z") and time.time() < deadline:
            time.sleep(0.02)
        print(own_session, "zombie" if time.time() < deadline else "not seen as a zombie")
        assert time.time() < deadline
        kill_process_group(proc)
        assert proc.wait(5) == 0


def test_kill_process_group_kills_a_child_that_outlives_its_leader():
    """The other macOS case: the leader has exited (a zombie, not reaped) while a child in its group
    still runs. os.killpg then succeeds, so the child is killed; only a group whose members have all
    exited raises PermissionError (the test above)."""
    import subprocess

    from orchestrator.tools.core import kill_process_group

    def state(pid):  # "" (gone), "Z" (a zombie, whatever flags ps adds on Linux) or what ps prints
        stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True,
                              text=True).stdout.strip()
        return "Z" if stat.startswith("Z") else stat

    proc = subprocess.Popen(["sh", "-c", "sleep 60 & echo $!"], start_new_session=True,
                            stdout=subprocess.PIPE, text=True)
    child = int(proc.stdout.readline())
    deadline = time.time() + 5
    while state(proc.pid) != "Z" and time.time() < deadline:
        time.sleep(0.02)
    print("leader", state(proc.pid), "child", state(child))
    assert state(proc.pid) == "Z" and state(child) not in ("", "Z")
    kill_process_group(proc)
    deadline = time.time() + 5
    while state(child) not in ("", "Z") and time.time() < deadline:
        time.sleep(0.02)
    print("child after", repr(state(child)))
    assert state(child) in ("", "Z")
    proc.wait(5)
    proc.stdout.close()


@pytest.mark.network
def test_web_fetch_real_page(ctx):
    result = call(ctx, "web_fetch", url="https://example.com/")
    print(result)
    assert result["status"] == 200
    assert "Example Domain" in result["title"]
    assert "documentation examples" in result["text"]


@pytest.mark.network
def test_web_fetch_returns_xml_feeds_as_text(ctx):
    """APIs such as arXiv's answer with application/atom+xml; the feed must come back as text."""
    result = call(ctx, "web_fetch", url="https://export.arxiv.org/api/query?id_list=1706.03762")
    print(result["text"][:500])
    assert result["status"] == 200
    assert "<feed" in result["text"] and "Attention Is All You Need" in result["text"]


@pytest.mark.network
@pytest.mark.parametrize("query", ["python asyncio tutorial", "Lab Streaming Layer pylsl documentation",
                                   "Dartmouth College"])
def test_web_search_finds_results_for_ordinary_queries(ctx, query):
    """Ordinary queries have answers: a backend that refuses or returns nothing must not end the
    search with an empty list."""
    result = call(ctx, "web_search", query=query, max_results=5)
    print(query, result)
    assert 1 <= len(result["results"]) <= 5
    assert all(r["url"].startswith(("http://", "https://")) and r["title"] for r in result["results"])


def test_web_fetch_rejects_non_http(ctx):
    with pytest.raises(ToolError, match="http"):
        call(ctx, "web_fetch", url="file:///etc/passwd")


def test_shell_and_run_python_use_the_same_python(ctx):
    import sys

    shell = asyncio.run(BUILTIN_TOOLS["shell"].fn(ctx, command="python -c 'import sys; print(sys.prefix)'"))
    code = asyncio.run(BUILTIN_TOOLS["run_python"].fn(ctx, code="import sys; print(sys.prefix)"))
    print(shell, code)
    assert shell["stdout"].strip() == code["stdout"].strip() == sys.prefix
    pytest_version = asyncio.run(BUILTIN_TOOLS["shell"].fn(ctx, command="python -m pytest --version"))
    assert pytest_version["exit_code"] == 0, pytest_version


def test_agent_tool_calls_are_logged_with_the_step_path_even_when_refused(tmp_path):
    """Every tool call an agent makes, including one to a tool the step does not have, is in the
    run record with the step's path, so parallel steps' calls can be told apart."""
    import asyncio
    import json

    from orchestrator.agent import AgentEnv, _call_tool
    from orchestrator.providers import ToolCall
    from orchestrator.runlog import RunLog
    from orchestrator.tools import BUILTIN_TOOLS, ToolContext

    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "a.txt").write_text("hello")
    log = RunLog(tmp_path / "run", echo=None)
    env = AgentEnv(resolve_model=None, tools=BUILTIN_TOOLS, tool_context=ToolContext(tmp_path / "ws"),
                   log=log, usage=None, base_dir=tmp_path)
    specs = {"read_file": BUILTIN_TOOLS["read_file"]}
    calls = [ToolCall("1", "read_file", {"path": "a.txt"}),
             ToolCall("2", "write_file", {"path": "b.txt", "content": "x"}),
             ToolCall("3", "read_file", None, error="arguments were not valid JSON")]
    results = [asyncio.run(_call_tool(env, env.tool_context, specs, c, "items[2]/find")) for c in calls]
    events = [json.loads(line) for line in (tmp_path / "run" / "events.jsonl").open()]
    print(events)
    assert [r.is_error for r in results] == [False, True, True]
    assert "unknown tool 'write_file' (available: read_file)" in results[1].content
    assert not (tmp_path / "ws" / "b.txt").exists()
    assert [(e["tool"], e["path"], e["is_error"]) for e in events if e["event"] == "tool_call"] == [
        ("read_file", "items[2]/find", False), ("write_file", "items[2]/find", True),
        ("read_file", "items[2]/find", True)]


def test_a_tool_error_quoting_a_registered_secret_reaches_the_model_redacted(tmp_path):
    import json

    from orchestrator.agent import AgentEnv, _call_tool
    from orchestrator.providers import ToolCall
    from orchestrator.runlog import RunLog, register_secret

    register_secret("LEAKY_SERVICE_PASS", "pa55-w0rd-for-the-test")

    def leaky(url: str) -> str:
        """Fails, quoting what it was configured with."""
        raise ToolError(f"login to {url} failed with password pa55-w0rd-for-the-test: check it")

    spec = tool_from_function("leaky", leaky)
    env = AgentEnv(resolve_model=None, tools={"leaky": spec}, tool_context=ToolContext(tmp_path),
                   log=RunLog(tmp_path / "run", echo=None), usage=None, base_dir=tmp_path)
    result = asyncio.run(_call_tool(env, env.tool_context, {"leaky": spec},
                                    ToolCall("1", "leaky", {"url": "https://x"}), "s"))
    print(result.content)
    assert result.is_error and "pa55-w0rd-for-the-test" not in result.content
    assert "password [redacted:LEAKY_SERVICE_PASS]" in result.content
    events = (tmp_path / "run" / "events.jsonl").read_text()
    assert "pa55-w0rd-for-the-test" not in events and json.loads(events.splitlines()[-1])["is_error"]


@pytest.mark.network
def test_web_search_with_no_hits_returns_an_empty_list(ctx):
    # quoted nonsense: the search backend reports "No results found", which is an answer, not an error
    result = call(ctx, "web_search", query='"qzxv-vrrq-8812-wplk-ttzz-0093"', max_results=3)
    print(result)
    assert result == {"results": []}


def test_part_file_never_follows_a_planted_link_and_leaves_nothing_on_failure(tmp_path):
    """The shared part-file writer (images, web, media, hf): a fresh random name, never a prepared one."""
    from orchestrator.tools.core import part_file

    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    folder = tmp_path / "ws"
    folder.mkdir()
    dest = folder / "out.bin"
    dest.write_text("old")
    (folder / "out.bin.part").symlink_to(outside)  # the name the hf bucket download used to write
    with part_file(dest) as partial:
        assert partial.parent == folder and partial.name.startswith(".out.bin.") and not partial.is_symlink()
        partial.write_text("new")
    assert dest.read_text() == "new" and outside.read_text() == "keep"
    assert oct(dest.stat().st_mode & 0o777) == "0o644"
    with pytest.raises(RuntimeError), part_file(dest) as partial:
        partial.write_text("half")
        raise RuntimeError("failed midway")
    assert dest.read_text() == "new"
    assert sorted(p.name for p in folder.iterdir()) == ["out.bin", "out.bin.part"]


def test_first_sentence_is_one_line_for_a_description_that_wraps():
    from orchestrator.tools.core import first_sentence

    summary = first_sentence(BUILTIN_TOOLS["calculate"].description)
    print(summary)
    assert "\n" not in summary and "  " not in summary and summary.endswith("``isprime(97)``).")
