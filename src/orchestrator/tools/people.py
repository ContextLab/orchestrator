"""People tools: ask the person at the terminal a question, or send a message out of band.

``ask_human`` talks to the run's *controlling terminal* (``/dev/tty``), not to stdin or stdout, which
a pipeline run may have redirected; only where there is no controlling terminal does it fall back to
stdin, and then only when stdin is a terminal. A run with neither (cron, CI, a server) cannot ask
anyone, so the tool raises a ToolError at once instead of waiting forever.

``notify`` sends a message through a channel the *user* configured in
``~/.config/orchestrator/notify.yaml`` (or the file named by ``ORCHESTRATOR_NOTIFY_CONFIG``): the
model chooses only a channel name, never an address or a URL. Secrets are read from environment
variables named in the file, and a literal secret in the file is refused.

Neither tool runs code, so neither is a code tool. ``notify`` does send text outside the machine, but
only to destinations the user has configured, which is what an approval of the tool means.
"""

from __future__ import annotations

import asyncio
import os
import re
import select
import smtplib
import ssl
import sys
import threading
import time
import weakref
from email.message import EmailMessage
from pathlib import Path
from typing import Any, TypedDict

import yaml

from ..runlog import register_secret
from .core import ToolContext, ToolError, ToolSpec, _truncate, tool_from_function
from .web import _network

CODE: set[str] = set()

MAX_TRIES = 3  # answers ask_human accepts before it gives up
ASK_TIMEOUT = 3600.0  # ask_human waits this long for a person (other tools wait 5 minutes)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")  # all but newline and tab: no escape sequences
_BIDI = re.compile("[\u202a-\u202e\u2066-\u2069]")  # text-direction controls can fake prompt lines
_ASKING = threading.Lock()  # guards the terminal across event loops; the asyncio lock below queues
_QUEUES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()


# ------------------------------------------------------------------ ask_human
class AskHumanResult(TypedDict):
    answer: str


def _terminal() -> tuple[int, bool]:
    """``(fd, owned)``: the controlling terminal, else stdin when it is a terminal."""
    try:
        return os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY), True
    except OSError:
        pass
    try:
        if sys.stdin.isatty():
            return sys.stdin.fileno(), False
    except (ValueError, AttributeError):  # stdin closed or replaced
        pass
    raise ToolError("there is no terminal to ask on (the run is not interactive): run the pipeline "
                    "from a terminal, or leave ask_human out of unattended steps")


def _write(fd: int, text: str) -> None:
    data = text.encode()
    while data:
        data = data[os.write(fd, data):]


def _read_line(fd: int, buffer: bytearray, deadline: float, stop: threading.Event, timeout: float) -> str:
    while b"\n" not in buffer:
        if stop.is_set():
            raise ToolError("ask_human was cancelled before an answer arrived")
        left = deadline - time.monotonic()
        if left <= 0:
            raise ToolError(f"nobody answered within {timeout:g} s (the fixed limit for one "
                            "question): ask again when someone is at the terminal")
        if not select.select([fd], [], [], min(left, 0.2))[0]:
            continue
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            chunk = b""
        if not chunk:
            raise ToolError("the terminal closed before an answer arrived: run the pipeline from a "
                            "terminal that stays open")
        buffer += chunk
    line, _, rest = bytes(buffer).partition(b"\n")
    buffer[:] = rest
    return line.decode(errors="replace").strip()


def _match(answer: str, choices: list[str]) -> str | None:
    if answer.isdecimal() and 1 <= int(answer) <= len(choices):
        return choices[int(answer) - 1]
    return answer if answer in choices else None


def _converse(fd: int, question: str, choices: list[str] | None, timeout: float,
              stop: threading.Event) -> str:
    deadline = time.monotonic() + timeout
    buffer = bytearray()
    lines = ["", question]
    if choices:
        lines += [f"  {i}) {c}" for i, c in enumerate(choices, 1)]
    _write(fd, "\n".join(lines) + "\n")
    problem = ""
    for _ in range(MAX_TRIES):
        _write(fd, (f"{problem}\n" if problem else "") + "> ")
        answer = _read_line(fd, buffer, deadline, stop, timeout)
        if not choices:
            if answer:
                return _truncate(answer)
            problem = "Please type an answer."
            continue
        matched = _match(answer, choices)
        if matched is not None:
            return matched
        problem = f"Not one of the choices: enter a number from 1 to {len(choices)}, or the text."
    if choices:
        raise ToolError(f"no valid answer after {MAX_TRIES} tries (choices: {', '.join(choices)}): "
                        "ask again")
    raise ToolError(f"no answer after {MAX_TRIES} tries: ask again")


def _ask(question: str, choices: list[str] | None, timeout: float, stop: threading.Event) -> str:
    """The whole exchange, in a worker thread: open the terminal, ask, close it. The caller has
    already waited for its turn, so taking the thread lock is instant unless another event loop is
    asking (then it waits at most 5 s)."""
    if stop.is_set():
        raise ToolError("ask_human was cancelled before an answer arrived")
    if not _ASKING.acquire(timeout=5):
        raise ToolError("another question is waiting for an answer on the terminal: ask again later")
    try:
        fd, owned = _terminal()
        try:
            return _converse(fd, question, choices, timeout, stop)
        finally:
            if owned:
                os.close(fd)
    finally:
        _ASKING.release()


async def ask_human(question: str, choices: list[str] | None = None, *,
                    context: ToolContext) -> AskHumanResult:
    """Ask the person at the terminal a question and return ``{answer}``. With ``choices`` the answer
    is validated: they are shown numbered, the person types a number or the exact text, and the
    answer returned is the choice's text (a wrong answer is asked again, up to 3 tries). Without
    choices any non-empty text is accepted. Waits up to an hour for each question; questions asked at
    the same time are put one after another, each waiting up to an hour for its turn. Needs an
    interactive run: with no terminal it is an error straight away."""
    question = _BIDI.sub("", _CONTROL.sub("", question)).strip()
    if not question:
        raise ToolError("question is empty: say what to ask the person")
    if choices is not None:
        choices = [" ".join(_BIDI.sub("", _CONTROL.sub("", c)).split()) for c in choices]
        if not choices or any(not c for c in choices) or len(set(choices)) != len(choices):
            raise ToolError("choices must be a non-empty list of distinct, non-empty texts: fix the "
                            "list, or leave choices out to take free text")
    timeout = max(context.shell_timeout, ASK_TIMEOUT)
    queue = _QUEUES.setdefault(asyncio.get_running_loop(), asyncio.Lock())
    try:  # waiting for our turn holds no thread
        async with asyncio.timeout(timeout):
            await queue.acquire()
    except TimeoutError:
        raise ToolError(f"another question is waiting for an answer, and this one waited "
                        f"{timeout:g} s for its turn: answer it, or ask again later") from None
    stop = threading.Event()
    try:
        answer = await asyncio.to_thread(_ask, _truncate(question), choices, timeout, stop)
    finally:
        stop.set()
        queue.release()
    return {"answer": answer}


# ------------------------------------------------------------------ notify
class NotifyResult(TypedDict):
    sent: bool
    channel: str


NOTIFY_CONFIG_ENV = "ORCHESTRATOR_NOTIFY_CONFIG"
_SMTP_KEYS = {"host", "port", "starttls", "username_env", "password_env", "from", "to"}
_LITERALS = {"url": "url_env", "password": "password_env", "username": "username_env",
             "user": "username_env", "token": "url_env", "secret": "password_env"}
_EXAMPLE = ("work:\n  webhook:\n    url_env: WORK_WEBHOOK_URL\nmail:\n  smtp:\n    host: smtp.example.org\n"
            "    port: 587\n    starttls: true\n    username_env: SMTP_USER\n    password_env: SMTP_PASS\n"
            "    from: bot@example.org\n    to: me@example.org")


def config_path() -> Path:
    override = os.environ.get(NOTIFY_CONFIG_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "orchestrator" / "notify.yaml"


def _channels() -> dict[str, Any]:
    path = config_path()
    try:
        text = path.read_text()
    except OSError:
        raise ToolError(f"no notify channels are configured ({path} cannot be read): create it, "
                        f"for example:\n{_EXAMPLE}") from None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ToolError(f"{path} is not valid YAML ({type(exc).__name__}): fix the file") from None
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise ToolError(f"{path} must be a mapping of channel name to its settings: for example:\n{_EXAMPLE}")
    return data


def _env(name: Any, channel: str, what: str) -> str:
    if not isinstance(name, str) or not re.fullmatch(r"\w+", name):
        raise ToolError(f"channel '{channel}': {what} must be the NAME of an environment variable")
    value = os.environ.get(name)
    if not value:
        raise ToolError(f"channel '{channel}': environment variable {name} is not set: export {name} "
                        "before the run")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ToolError(f"environment variable {name} holds a control character (a newline, say): "
                        "remove it")
    register_secret(name, value)
    return value


def _refuse_literals(channel: str, spec: dict[str, Any]) -> None:
    for key in spec:
        if key in _LITERALS:
            raise ToolError(f"channel '{channel}' has a literal '{key}': a secret written in a file "
                            "can leak (backups, git), so give the NAME of an environment variable as "
                            f"'{_LITERALS[key]}' and export it")


def _check_keys(channel: str, kind: str, spec: Any, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ToolError(f"channel '{channel}': '{kind}' must be a mapping: for example:\n{_EXAMPLE}")
    _refuse_literals(channel, spec)
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise ToolError(f"channel '{channel}': unknown {kind} setting '{unknown[0]}': use only "
                        f"{', '.join(sorted(allowed))}")
    return spec


async def _post_webhook(context: ToolContext, channel: str, spec: Any, message: str,
                        subject: str | None) -> None:
    spec = _check_keys(channel, "webhook", spec, {"url_env"})
    url = _env(spec.get("url_env"), channel, "url_env")
    if not url.startswith(("http://", "https://")):
        raise ToolError(f"channel '{channel}': the webhook URL must start with http:// or https://")
    async with _network(context, f"notify '{channel}'", follow=False) as client:
        try:
            resp = await client.post(url, json={"text": message, "subject": subject})
        except Exception as exc:  # httpx puts the URL (a secret) in some messages: say only the kind
            raise ToolError(f"notify '{channel}' failed: {type(exc).__name__}: check that the webhook "
                            "is reachable and its URL is current") from None
    if resp.status_code >= 300:
        raise ToolError(f"notify '{channel}' failed: the webhook answered HTTP {resp.status_code}: "
                        "check that its URL is still valid")


def _recipients(channel: str, value: Any) -> list[str]:
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not items or not all(isinstance(i, str) and i for i in items):
        raise ToolError(f"channel '{channel}': 'to' must be an address or a list of addresses")
    return items


def _send_mail(channel: str, spec: dict[str, Any], message: str, subject: str | None,
               timeout: float) -> None:
    host = spec.get("host")
    if not isinstance(host, str) or not host or not isinstance(spec.get("from"), str):
        raise ToolError(f"channel '{channel}': smtp needs 'host' and 'from' (and 'to'): see the example")
    starttls = spec.get("starttls", True)
    port = spec.get("port", 587 if starttls else 25)
    if not isinstance(starttls, bool) or not isinstance(port, int) or isinstance(port, bool):
        raise ToolError(f"channel '{channel}': 'starttls' must be true or false and 'port' a number")
    recipients = _recipients(channel, spec.get("to"))
    user_env, pass_env = spec.get("username_env"), spec.get("password_env")
    if (user_env is None) != (pass_env is None):
        raise ToolError(f"channel '{channel}': give both username_env and password_env, or neither")
    if user_env and not starttls and host not in ("localhost", "127.0.0.1", "::1"):
        raise ToolError(f"channel '{channel}': logging in without starttls would send the password in "
                        "the clear: set starttls: true")
    username = _env(user_env, channel, "username_env") if user_env else None
    password = _env(pass_env, channel, "password_env") if pass_env else None
    if port == 465:
        raise ToolError(f"channel '{channel}': port 465 (implicit TLS) is not supported: use port 587 "
                        "with starttls: true")
    for key, text in (("from", spec["from"]), *(("to", r) for r in recipients)):
        if any(c in text for c in "\r\n"):
            raise ToolError(f"channel '{channel}': '{key}' contains a line break: write one plain address")
    mail = EmailMessage()
    mail["From"], mail["To"] = spec["from"], ", ".join(recipients)
    mail["Subject"] = re.sub(r"\s+", " ", subject or "orchestrator notification").strip()[:200]
    mail.set_content(message)
    try:
        with smtplib.SMTP(host, port, timeout=timeout) as server:
            if starttls:
                server.starttls(context=ssl.create_default_context())
            if username is not None:
                server.login(username, password)
            server.send_message(mail)
    except smtplib.SMTPAuthenticationError:
        raise ToolError(f"notify '{channel}' failed: the mail server refused the login: check "
                        f"{user_env} and {pass_env}") from None
    except (smtplib.SMTPException, OSError) as exc:
        raise ToolError(f"notify '{channel}' failed: {type(exc).__name__}: {exc}: check the host, port "
                        "and starttls settings") from exc


async def notify(channel: str, message: str, subject: str | None = None, *,
                 context: ToolContext) -> NotifyResult:
    """Send ``message`` (with an optional ``subject``) through a channel the user configured in
    ``~/.config/orchestrator/notify.yaml`` (or the file ``ORCHESTRATOR_NOTIFY_CONFIG`` names): a
    webhook (the text is POSTed as JSON
    ``{"text", "subject"}``, the shape Slack-style incoming webhooks take; Discord webhooks need a
    ``content`` field instead, so they do not suit) or an SMTP mailbox. ``channel`` is the name used
    in that file; an unknown one is an error that lists the configured names. Example file::

        work:
          webhook:
            url_env: WORK_WEBHOOK_URL
        mail:
          smtp:
            host: smtp.example.org
            port: 587
            starttls: true
            username_env: SMTP_USER
            password_env: SMTP_PASS
            from: bot@example.org
            to: me@example.org

    ``url_env`` and the ``*_env`` settings name environment variables that hold the secrets.
    Returns ``{sent: true,
    channel}`` once the webhook or mail server accepted it."""
    channels = _channels()
    if channel not in channels:
        raise ToolError(f"unknown channel '{channel}': use one of {', '.join(sorted(channels))} "
                        f"(configured in {config_path()})")
    if not message.strip():
        raise ToolError("message is empty: say what to send")
    message = _truncate(message)
    spec = channels[channel]
    kinds = [k for k in ("webhook", "smtp") if k in spec]
    if len(kinds) != 1:
        raise ToolError(f"channel '{channel}' needs exactly one of 'webhook' or 'smtp' "
                        f"(only one, not both): for example:\n{_EXAMPLE}")
    if kinds[0] == "webhook":
        await _post_webhook(context, channel, spec["webhook"], message, subject)
    else:
        smtp = _check_keys(channel, "smtp", spec["smtp"], _SMTP_KEYS)
        await asyncio.to_thread(_send_mail, channel, smtp, message, subject, context.fetch_timeout)
    return {"sent": True, "channel": channel}


TOOLS: list[ToolSpec] = [tool_from_function(fn.__name__, fn) for fn in (ask_human, notify)]
