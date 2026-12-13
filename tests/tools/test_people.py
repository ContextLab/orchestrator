"""ask_human and notify, run for real: ask_human in a child process whose controlling terminal is a
real pty, notify against a real local SMTP server (aiosmtpd) and a real local HTTP server. The live
test posts to the webhook named by ORCHESTRATOR_TEST_WEBHOOK (its URL is read from that variable)."""

import asyncio
import fcntl
import http.server
import json
import os
import pty
import select
import socket
import subprocess
import sys
import termios
import threading
import time

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError


def call(name: str, ctx: ToolContext, **args):
    return asyncio.run(BUILTIN_TOOLS[name].fn(ctx, **args))


def err(name: str, ctx: ToolContext, **args) -> str:
    with pytest.raises(ToolError) as exc:
        call(name, ctx, **args)
    print(exc.value)
    return str(exc.value)


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(tmp_path)


# ---------------------------------------------------------------- ask_human
_CHILD = """
import asyncio, json, sys
from orchestrator.tools import BUILTIN_TOOLS, ToolContext, ToolError, people
args = json.loads(sys.argv[1])
if 'timeout' in args:  # a short wait for the test; a person gets people.ASK_TIMEOUT (an hour)
    people.ASK_TIMEOUT = args.pop('timeout')
ctx = ToolContext(__import__('pathlib').Path('.'), shell_timeout=0)  # ask_human waits ASK_TIMEOUT
try:
    out = asyncio.run(BUILTIN_TOOLS['ask_human'].fn(ctx, **args))
    print(json.dumps({'ok': out}))
except ToolError as exc:
    print(json.dumps({'error': str(exc)}))
"""


def _ask_in_pty(args: dict, typed: list[str], stdin=subprocess.DEVNULL, timeout: float = 20):
    """Run ask_human in a child that has a pty as its controlling terminal (stdin is /dev/null, so
    only /dev/tty can answer), type ``typed`` lines on the master. Returns (result, terminal text)."""
    master, slave = pty.openpty()

    def adopt():
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

    proc = subprocess.Popen([sys.executable, "-c", _CHILD, json.dumps(args)], stdin=stdin,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=adopt,
                            close_fds=True, text=True)
    screen = b""
    try:
        lines = list(typed)
        deadline = time.monotonic() + timeout
        while proc.poll() is None and time.monotonic() < deadline:
            ready, _, _ = select.select([master], [], [], 0.1)
            if ready:
                try:
                    chunk = os.read(master, 4096)
                except OSError:
                    break
                screen += chunk
                if lines and screen.rstrip().endswith(b">"):
                    os.write(master, (lines.pop(0) + "\n").encode())
                    screen += b"\n"
        out, errs = proc.communicate(timeout=10)
    finally:
        proc.kill()
        os.close(master)
        os.close(slave)
    print("terminal:", screen.decode(errors="replace"))
    print("stderr:", errs)
    return json.loads(out.strip().splitlines()[-1]), screen.decode(errors="replace")


def test_ask_human_free_text_through_a_real_pty():
    result, screen = _ask_in_pty({"question": "Ship it?"}, ["yes"])
    assert result == {"ok": {"answer": "yes"}}
    assert "Ship it?" in screen


def test_ask_human_choice_by_number_and_by_text():
    args = {"question": "Which colour?", "choices": ["red", "green", "blue"]}
    result, screen = _ask_in_pty(args, ["2"])
    assert result == {"ok": {"answer": "green"}}
    assert "1) red" in screen and "3) blue" in screen
    result, _ = _ask_in_pty(args, ["blue"])
    assert result == {"ok": {"answer": "blue"}}


def test_ask_human_reprompts_then_gives_up():
    args = {"question": "Which colour?", "choices": ["red", "green"]}
    result, screen = _ask_in_pty(args, ["purple", "7", "green"])
    assert result == {"ok": {"answer": "green"}}
    assert screen.count(">") >= 3
    result, _ = _ask_in_pty(args, ["a", "b", "c", "d", "e", "f"])
    assert "error" in result and "red" in result["error"] and "green" in result["error"]


def test_ask_human_times_out_when_nobody_answers():
    start = time.monotonic()
    result, _ = _ask_in_pty({"question": "Anyone?", "timeout": 1}, [])
    assert "error" in result and "1 s" in result["error"]
    assert time.monotonic() - start < 15


def test_ask_human_waits_an_hour_whatever_the_shell_timeout():
    from orchestrator.tools import people

    assert people.ASK_TIMEOUT == 3600
    assert "Waits up to an hour for each question" in BUILTIN_TOOLS["ask_human"].description
    result, _ = _ask_in_pty({"question": "Anyone?", "timeout": 1}, [])
    assert "within 1 s (the fixed limit for one question)" in result["error"]


def test_ask_human_end_of_input_is_an_error():
    result, _ = _ask_in_pty({"question": "q"}, ["\x04"])  # Ctrl-D at the start of a line
    assert "error" in result and "closed" in result["error"]


def test_ask_human_falls_back_to_stdin_when_it_is_a_terminal():
    """No controlling terminal (setsid, no TIOCSCTTY), but stdin is a pty slave."""
    master, slave = pty.openpty()
    proc = subprocess.Popen([sys.executable, "-c", _CHILD, json.dumps({"question": "Ready?"})],
                            stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True, text=True)
    screen = b""
    deadline = time.monotonic() + 20
    while not screen.rstrip().endswith(b">") and time.monotonic() < deadline:
        if select.select([master], [], [], 0.1)[0]:
            screen += os.read(master, 4096)
    os.write(master, b"yes\n")
    out, errs = proc.communicate(timeout=20)
    os.close(master)
    os.close(slave)
    print(screen, out, errs)
    assert json.loads(out.strip().splitlines()[-1]) == {"ok": {"answer": "yes"}}
    assert b"Ready?" in screen


def test_ask_human_without_a_terminal_is_an_error():
    proc = subprocess.run([sys.executable, "-c", _CHILD, json.dumps({"question": "Ship it?"})],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
                          start_new_session=True)
    print(proc.stdout, proc.stderr)
    msg = json.loads(proc.stdout.strip().splitlines()[-1])["error"]
    assert "terminal" in msg and "interactive" in msg


def test_ask_human_in_this_process_is_an_error_or_answers_nothing(ctx):
    # pytest captures stdin, and CI has no terminal; where a terminal exists the test is skipped
    try:
        fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    except OSError:
        assert "terminal" in err("ask_human", ctx, question="q")
    else:
        os.close(fd)
        pytest.skip("this process has a controlling terminal, so ask_human would wait for a person")


def test_ask_human_validates_its_arguments(ctx):
    assert "question" in err("ask_human", ctx, question="  ")
    assert "choices" in err("ask_human", ctx, question="q", choices=[])
    assert "choices" in err("ask_human", ctx, question="q", choices=["a", "a"])
    assert "choices" in err("ask_human", ctx, question="q", choices=["a", ""])


# ---------------------------------------------------------------- notify
from aiosmtpd.controller import Controller  # noqa: E402


class _Inbox:
    def __init__(self):
        self.messages = []

    async def handle_DATA(self, server, session, envelope):
        self.messages.append(envelope)
        return "250 OK"


class _Auth:
    def __init__(self, user, password):
        self.user, self.password = user, password
        self.logins = []

    def __call__(self, server, session, envelope, mechanism, auth_data):
        from aiosmtpd.smtp import AuthResult

        self.logins.append((auth_data.login.decode(), auth_data.password.decode()))
        ok = self.logins[-1] == (self.user, self.password)
        return AuthResult(success=ok, handled=False if not ok else True)


@pytest.fixture
def smtp_server():
    inbox = _Inbox()
    auth = _Auth("mailer", "s3cret-password")
    with socket.socket() as probe:  # aiosmtpd needs a real port to connect to when it starts
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    controller = Controller(inbox, hostname="127.0.0.1", port=port, authenticator=auth,
                            auth_required=False, auth_require_tls=False)
    controller.start()
    controller.inbox, controller.auth = inbox, auth
    yield controller
    controller.stop()


class _Hook(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.seen.append((self.path, json.loads(body)))
        self.send_response(self.server.status)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def hook_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hook)
    server.seen, server.status = [], 200
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(5)


@pytest.fixture
def config(tmp_path, monkeypatch):
    """Write a notify.yaml under tmp_path and point the tool at it (never the real home config)."""
    path = tmp_path / "notify.yaml"
    monkeypatch.setenv("ORCHESTRATOR_NOTIFY_CONFIG", str(path))

    def write(text: str):
        path.write_text(text)

    return write


def test_notify_webhook_posts_json(ctx, config, hook_server, monkeypatch):
    port = hook_server.server_address[1]
    monkeypatch.setenv("TEST_HOOK_URL", f"http://127.0.0.1:{port}/services/abc")
    config("team:\n  webhook:\n    url_env: TEST_HOOK_URL\n")
    out = call("notify", ctx, channel="team", message="build done", subject="CI")
    print(out, hook_server.seen)
    assert out == {"sent": True, "channel": "team"}
    assert hook_server.seen == [("/services/abc", {"text": "build done", "subject": "CI"})]


def test_notify_webhook_without_subject(ctx, config, hook_server, monkeypatch):
    monkeypatch.setenv("TEST_HOOK_URL", f"http://127.0.0.1:{hook_server.server_address[1]}/x")
    config("team:\n  webhook:\n    url_env: TEST_HOOK_URL\n")
    call("notify", ctx, channel="team", message="hi")
    assert hook_server.seen == [("/x", {"text": "hi", "subject": None})]


def test_notify_webhook_failure_hides_the_url(ctx, config, hook_server, monkeypatch):
    hook_server.status = 500
    url = f"http://127.0.0.1:{hook_server.server_address[1]}/token-in-path-12345"
    monkeypatch.setenv("TEST_HOOK_URL", url)
    config("team:\n  webhook:\n    url_env: TEST_HOOK_URL\n")
    msg = err("notify", ctx, channel="team", message="hi")
    assert "500" in msg and "token-in-path-12345" not in msg


def test_notify_registers_the_webhook_url_as_a_secret(ctx, config, hook_server, monkeypatch):
    from orchestrator.runlog import redact, secrets_in_environment

    url = f"http://127.0.0.1:{hook_server.server_address[1]}/hidden-path-98765"
    monkeypatch.setenv("TEST_HOOK_URL", url)
    config("team:\n  webhook:\n    url_env: TEST_HOOK_URL\n")
    call("notify", ctx, channel="team", message="hi")
    assert "hidden-path-98765" not in redact(f"posted to {url}", secrets_in_environment())


def test_notify_webhook_unreachable(ctx, config, monkeypatch):
    monkeypatch.setenv("TEST_HOOK_URL", "http://127.0.0.1:9/x")
    config("team:\n  webhook:\n    url_env: TEST_HOOK_URL\n")
    assert "failed" in err("notify", ctx, channel="team", message="hi")


def test_notify_smtp_sends_mail(ctx, config, smtp_server, monkeypatch):
    config(f"mail:\n  smtp:\n    host: 127.0.0.1\n    port: {smtp_server.port}\n    starttls: false\n"
           "    from: bot@example.org\n    to: [a@example.org, b@example.org]\n")
    out = call("notify", ctx, channel="mail", message="line one\nline two", subject="Run finished\nBcc: x@y")
    print(out)
    assert out == {"sent": True, "channel": "mail"}
    (env,) = smtp_server.inbox.messages
    assert env.mail_from == "bot@example.org"
    assert env.rcpt_tos == ["a@example.org", "b@example.org"]
    text = env.content.decode()
    print(text)
    assert "Subject: Run finished Bcc: x@y" in text  # a newline in the subject cannot add a header
    assert "line two" in text


def test_notify_smtp_logs_in_with_env_credentials(ctx, config, smtp_server, monkeypatch):
    monkeypatch.setenv("TEST_SMTP_USER", "mailer")
    monkeypatch.setenv("TEST_SMTP_PASS", "s3cret-password")
    config(f"mail:\n  smtp:\n    host: 127.0.0.1\n    port: {smtp_server.port}\n    starttls: false\n"
           "    username_env: TEST_SMTP_USER\n    password_env: TEST_SMTP_PASS\n"
           "    from: bot@example.org\n    to: a@example.org\n")
    call("notify", ctx, channel="mail", message="hello")
    assert smtp_server.auth.logins == [("mailer", "s3cret-password")]
    assert len(smtp_server.inbox.messages) == 1


def test_notify_smtp_wrong_password_is_an_error_without_the_password(ctx, config, smtp_server, monkeypatch):
    monkeypatch.setenv("TEST_SMTP_USER", "mailer")
    monkeypatch.setenv("TEST_SMTP_PASS", "wrong-password-1")
    config(f"mail:\n  smtp:\n    host: 127.0.0.1\n    port: {smtp_server.port}\n    starttls: false\n"
           "    username_env: TEST_SMTP_USER\n    password_env: TEST_SMTP_PASS\n"
           "    from: bot@example.org\n    to: a@example.org\n")
    msg = err("notify", ctx, channel="mail", message="hello")
    assert "wrong-password-1" not in msg and "TEST_SMTP_PASS" in msg
    assert smtp_server.inbox.messages == []


def test_notify_smtp_credentials_need_tls_unless_loopback(ctx, config, monkeypatch):
    monkeypatch.setenv("TEST_SMTP_USER", "mailer")
    monkeypatch.setenv("TEST_SMTP_PASS", "s3cret-password")
    config("mail:\n  smtp:\n    host: smtp.example.org\n    starttls: false\n"
           "    username_env: TEST_SMTP_USER\n    password_env: TEST_SMTP_PASS\n"
           "    from: bot@example.org\n    to: a@example.org\n")
    assert "starttls" in err("notify", ctx, channel="mail", message="hello")


def test_notify_smtp_unreachable(ctx, config):
    config("mail:\n  smtp:\n    host: 127.0.0.1\n    port: 9\n    starttls: false\n"
           "    from: bot@example.org\n    to: a@example.org\n")
    msg = err("notify", ctx, channel="mail", message="hello")
    assert "notify 'mail' failed" in msg and "ConnectionRefusedError" in msg


def test_notify_unknown_channel_lists_the_configured_ones(ctx, config):
    config("team:\n  webhook:\n    url_env: X\nmail:\n  smtp:\n    host: h\n    from: a@b.c\n    to: d@e.f\n")
    msg = err("notify", ctx, channel="pager", message="hi")
    assert "pager" in msg and "team" in msg and "mail" in msg


def test_notify_missing_config_says_where_to_create_it(ctx, config):
    msg = err("notify", ctx, channel="team", message="hi")
    assert "notify.yaml" in msg


def test_notify_refuses_literal_secrets(ctx, config):
    for text, word in (
        ("t:\n  webhook:\n    url: https://hooks.example.org/abc\n", "url_env"),
        ("t:\n  smtp:\n    host: h\n    password: hunter2hunter2\n    from: a@b.c\n    to: d@e.f\n",
         "password_env"),
        ("t:\n  smtp:\n    host: h\n    username: bob\n    from: a@b.c\n    to: d@e.f\n", "username_env"),
    ):
        config(text)
        msg = err("notify", ctx, channel="t", message="hi")
        assert word in msg and "environment" in msg
        assert "hunter2hunter2" not in msg


def test_notify_config_errors(ctx, config, monkeypatch):
    config("t:\n  webhook:\n    url_env: NOPE_NOT_SET_12345\n")
    monkeypatch.delenv("NOPE_NOT_SET_12345", raising=False)
    assert "NOPE_NOT_SET_12345" in err("notify", ctx, channel="t", message="hi")
    config("t: {}\n")
    assert "webhook" in err("notify", ctx, channel="t", message="hi")
    config("t:\n  webhook: {url_env: A}\n  smtp: {host: h}\n")
    assert "only one" in err("notify", ctx, channel="t", message="hi")
    config("- not a mapping\n")
    assert "mapping" in err("notify", ctx, channel="t", message="hi")
    config("t: [unclosed\n")
    assert "notify.yaml" in err("notify", ctx, channel="t", message="hi")
    config("t:\n  smtp:\n    host: h\n    from: a@b.c\n    to: d@e.f\n    bogus: 1\n")
    assert "bogus" in err("notify", ctx, channel="t", message="hi")
    config("t:\n  webhook: {url_env: A}\n")
    assert "message" in err("notify", ctx, channel="t", message=" ")


def test_notify_config_errors_show_the_example(ctx, config):
    for text in ("t:\n  webhook: oops\n", "t:\n  smtp: oops\n", "t: {}\n"):
        config(text)
        msg = err("notify", ctx, channel="t", message="hi")
        assert "url_env: WORK_WEBHOOK_URL" in msg and "starttls: true" in msg, msg
    assert "url_env: WORK_WEBHOOK_URL" in BUILTIN_TOOLS["notify"].description


def test_the_default_config_is_in_the_home_folder(monkeypatch, tmp_path):
    from orchestrator.tools import people

    monkeypatch.delenv("ORCHESTRATOR_NOTIFY_CONFIG", raising=False)
    assert people.config_path() == people.Path.home() / ".config" / "orchestrator" / "notify.yaml"


@pytest.mark.live
@pytest.mark.network
def test_notify_live_webhook(ctx, config, monkeypatch):
    url = os.environ.get("ORCHESTRATOR_TEST_WEBHOOK")
    if not url:
        pytest.skip("ORCHESTRATOR_TEST_WEBHOOK (a webhook URL to post a test message to) is not set")
    monkeypatch.setenv("TEST_LIVE_HOOK", url)
    config("live:\n  webhook:\n    url_env: TEST_LIVE_HOOK\n")
    out = call("notify", ctx, channel="live", message="orchestrator notify test", subject="test")
    assert out == {"sent": True, "channel": "live"}


def test_neither_is_a_code_tool():
    assert not {"ask_human", "notify"} & CODE_TOOLS


_TWO = """
import asyncio, json
from pathlib import Path
from orchestrator.tools import BUILTIN_TOOLS, ToolContext

async def main():
    ctx = ToolContext(Path('.'), shell_timeout=30)
    ask = BUILTIN_TOOLS['ask_human'].fn
    a, b = await asyncio.gather(ask(ctx, question='Question A?', choices=['red', 'green', 'blue']),
                                ask(ctx, question='Question B?'))
    print(json.dumps({'a': a, 'b': b}))

asyncio.run(main())
"""


def test_concurrent_asks_are_put_one_after_another_each_answer_to_its_own_question():
    master, slave = pty.openpty()

    def adopt():
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

    proc = subprocess.Popen([sys.executable, "-c", _TWO], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=adopt, text=True)
    seen, answered, snapshots = b"", 0, []
    deadline = time.monotonic() + 30
    try:
        while proc.poll() is None and time.monotonic() < deadline:
            if not select.select([master], [], [], 0.1)[0]:
                continue
            try:
                seen += os.read(master, 4096)
            except OSError:
                break
            if seen.rstrip().endswith(b">") and answered == len(snapshots):
                time.sleep(0.3)  # a second question printed now would show up: they must not overlap
                while select.select([master], [], [], 0.2)[0]:
                    seen += os.read(master, 4096)
                snapshots.append(seen.decode())
                last = seen.decode().rsplit("Question", 1)[1]
                os.write(master, b"2\n" if last.startswith(" A") else b"bravo\n")
                answered += 1
        out, errs = proc.communicate(timeout=20)
    finally:
        proc.kill()
        os.close(master)
        os.close(slave)
    print(seen.decode(errors="replace"), errs)
    assert json.loads(out.strip().splitlines()[-1]) == {"a": {"answer": "green"}, "b": {"answer": "bravo"}}
    first = snapshots[0]
    assert ("Question A?" in first) != ("Question B?" in first), "both prompts were on screen at once"


def test_ask_human_strips_bidi_controls_and_flattens_choices():
    result, screen = _ask_in_pty({"question": "Go\u202e?", "choices": ["a\nb", "c\u2066d"]}, ["1"])
    assert result == {"ok": {"answer": "a b"}}
    assert "\u202e" not in screen and "\u2066" not in screen and "2) cd" in screen


def test_notify_config_line_breaks_and_port_465(ctx, config):
    config("m:\n  smtp:\n    host: h\n    from: \"a@b.c\\nBcc: x@y.z\"\n    to: d@e.f\n")
    assert "'from'" in err("notify", ctx, channel="m", message="hi")
    config("m:\n  smtp:\n    host: h\n    from: a@b.c\n    to: [\"d@e.f\", \"g@h.i\\r\\nX: 1\"]\n")
    assert "'to'" in err("notify", ctx, channel="m", message="hi")
    config("m:\n  smtp:\n    host: h\n    port: 465\n    from: a@b.c\n    to: d@e.f\n")
    assert "465" in err("notify", ctx, channel="m", message="hi")


_MANY = """
import asyncio, sys, time
from pathlib import Path
from orchestrator.tools import BUILTIN_TOOLS, ToolContext, ToolError, people

async def main():
    n, timeout = int(sys.argv[1]), float(sys.argv[2])
    people.ASK_TIMEOUT = timeout  # a short wait for the test; a person gets an hour
    ctx = ToolContext(Path('.'), shell_timeout=0)
    ask = BUILTIN_TOOLS['ask_human'].fn
    tasks = [asyncio.create_task(ask(ctx, question=f'Question {i}?')) for i in range(n)]
    await asyncio.sleep(1.5)
    start = time.monotonic()
    await asyncio.to_thread(lambda: 1)
    print('POOL', round(time.monotonic() - start, 2), flush=True)
    if timeout > 100:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        print('CANCELLED', flush=True)
    else:
        results = await asyncio.gather(*tasks, return_exceptions=True)
        print('ERRORS', sum(isinstance(r, ToolError) and 'waiting for an answer' in str(r) for r in results),
              flush=True)

asyncio.run(main())
"""


def _run_many(n: int, timeout: float, wall: float):
    master, slave = pty.openpty()

    def adopt():
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

    start = time.monotonic()
    proc = subprocess.Popen([sys.executable, "-c", _MANY, str(n), str(timeout)], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=adopt, text=True)

    def drain():  # a terminal nobody reads can hold its last process back at exit
        while True:
            try:
                if not select.select([master], [], [], 0.2)[0]:
                    if proc.poll() is not None:
                        return
                elif not os.read(master, 65536):
                    return
            except (OSError, ValueError):
                return

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        out, errs = proc.communicate(timeout=wall)
        reader.join(5)
    finally:
        proc.kill()
        os.close(master)
        os.close(slave)
    print(out, errs, time.monotonic() - start)
    return out, time.monotonic() - start


def test_queued_asks_hold_no_threads_and_cancel_promptly():
    """40 asks (more than the thread pool) and nobody answers: other threaded work still runs, and
    cancelling everything ends the process at once."""
    out, took = _run_many(40, 300, wall=40)
    assert "CANCELLED" in out
    pool = float(out.split("POOL")[1].split()[0])
    assert pool < 1.0
    assert took < 15


def test_a_queued_ask_times_out_with_a_tool_error():
    out, took = _run_many(3, 3, wall=40)
    assert "ERRORS 2" in out  # the holder times out reading; the other two give up while queued
    assert took < 15
