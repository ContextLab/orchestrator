"""Agent steps: an LLM carries out one instruction and returns a typed value.

The loop for one agent step:

1. Send the task (instruction + inputs + the required output structure).
2. While the model calls tools, run them and send back the results (up to ``max_turns``).
3. Get the final answer under the output's JSON schema (constrained decoding where the provider
   supports it), parse it and validate it against the output type; on a mismatch, tell the model
   what was wrong and ask again (up to ``retries`` times).
4. Run the step's checks. If any fail, send the failures back in the same conversation and go to 2
   (up to ``max_attempts`` rounds). If they still fail, the step fails — it never reports success
   with output that did not pass.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any

from . import placeholders
from .functions import call_function, load_function
from .providers import ModelResponse, Session, ToolResult, TruncatedOutput, accepts_images, open_session
from .runlog import redact, secrets_in_environment
from .spec import AgentStep, ExprCheck, FunctionCheck, ReviewCheck
from .tools import ToolContext, ToolError, ToolSpec, call_tool
from .types import BOOLEAN, STRING, Type, describe_for_prompt, obj

SYSTEM_PROMPT = """\
You are one step of an automated pipeline. You are given one task, its inputs, and the exact \
structure your answer must have.

- Do the task as specified. Nobody will answer questions, so make reasonable decisions yourself.
- Use only the tools you are given, and use them to check facts rather than guessing.
- Never invent results (sources, numbers, test outcomes, file contents). If something could not be \
done, say so plainly in the answer.
- Finish with the final answer in the required structure."""

TRUNCATED_PROMPT = (
    "Your last reply was cut off at the output length limit and was discarded. Reply again, more "
    "concisely: no repetition, no commentary, nothing the required structure does not ask for.")

FINALIZE_PROMPT = "Now give your final answer, in exactly the required structure."

REVIEW_SYSTEM = """\
You are an independent reviewer in an automated pipeline. You did not produce the work you are \
reviewing. Judge it strictly against the criteria you are given. Approve only if it fully meets them; \
otherwise give specific, actionable feedback that says what is wrong and how to fix it. Reject only for \
a failure of the criteria: not for wording, emphasis or detail that the criteria do not ask for."""

REVIEW_OUTPUT = obj(approved=BOOLEAN, feedback=STRING)


class StepFailed(Exception):
    """A step could not produce a valid result."""


@dataclass
class AgentEnv:
    """What an agent needs from the run: models, tools, workspace and the run log."""

    resolve_model: Any  # Callable[[str | None], str]
    tools: dict[str, ToolSpec]
    tool_context: ToolContext
    log: Any  # RunLog
    usage: Any  # UsageTotals
    base_dir: Any  # Path for function checks
    reviewer_model: str | None = None


@dataclass
class AgentTask:
    instruction: str
    inputs: dict[str, Any]
    output: Type
    model: str
    tools: list[str] = field(default_factory=list)
    system: str | None = None
    max_turns: int = 30
    retries: int = 2


# ------------------------------------------------------------------ prompt building
def wraps_output(output: Type) -> bool:
    return output.kind != "object" or output.optional


def output_schema(output: Type) -> dict[str, Any]:
    """The JSON schema sent to the provider (the root must be an object)."""
    if wraps_output(output):
        return obj(result=output).json_schema()
    return output.json_schema()


def build_prompt(task: AgentTask) -> str:
    text, used = placeholders.render(task.instruction, task.inputs)
    parts = [f"<task>\n{text.strip()}\n</task>"]
    extra = {k: v for k, v in task.inputs.items() if k not in used}
    if extra:
        body = "\n\n".join(f'<input name="{k}">\n{placeholders.format_value(v)}\n</input>'
                             for k, v in extra.items())
        parts.append(f"<inputs>\n{body}\n</inputs>")
    shape = obj(result=task.output) if wraps_output(task.output) else task.output
    parts.append(
        "<answer_format>\nYour final answer must be a JSON object with this structure:\n"
        f"{describe_for_prompt(shape)}\n</answer_format>"
    )
    return "\n\n".join(parts)


# ----------------------------------------------------------------------- parsing
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def parse_answer(text: str, output: Type) -> tuple[Any, list[str]]:
    """Parse and validate a final answer. Returns (value, problems)."""
    cleaned = _THINK.sub("", text).strip()
    fence = _FENCE.match(cleaned)
    if fence:
        cleaned = fence.group(1)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, [f"the answer is not valid JSON ({exc.msg} at position {exc.pos})"]
    if wraps_output(output):
        if not isinstance(data, dict) or set(data) != {"result"}:
            return None, ["the answer must be a JSON object with exactly one key, 'result'"]
        data = data["result"]
    return data, output.validate(data)


# ------------------------------------------------------------------- tool calling
async def _call_tool(env: AgentEnv, context: ToolContext, specs: dict[str, ToolSpec], call: Any,
                     path: str) -> ToolResult:
    """Run one tool call. The call gets its own ``attach_images`` list (parallel calls and steps
    cannot take each other's images); what a successful call put there goes back with its result."""
    started = time.time()
    ctx = replace(context, step_path=path, attach_images=[])
    spec = specs.get(call.name)
    if call.error:
        content, is_error = call.error, True
    elif spec is None:
        content, is_error = f"unknown tool '{call.name}' (available: {', '.join(specs) or 'none'})", True
    else:
        try:
            result = await call_tool(spec, ctx, call.arguments)
            content, is_error = json.dumps(result, ensure_ascii=False, default=str), False
        except ToolError as exc:
            content, is_error = str(exc), True
        except TypeError as exc:
            content, is_error = f"bad arguments: {exc}", True
        except Exception as exc:  # a failing tool is reported to the model, not raised
            content, is_error = f"{type(exc).__name__}: {exc}", True
    if is_error:  # a message may quote a secret (a server's stderr, an echoed header): never show it
        content = redact(content, secrets_in_environment())
    env.log.event("tool_call", path=path, tool=call.name, arguments=call.arguments, is_error=is_error,
                  seconds=round(time.time() - started, 2), result=content[:4000])
    return ToolResult(call, content, is_error, [] if is_error else ctx.attach_images)


# --------------------------------------------------------------------- the loop
class Conversation:
    """An agent's conversation: the session plus the step's tools and output type."""

    def __init__(self, env: AgentEnv, task: AgentTask, path: str):
        self.env = env
        self.task = task
        self.path = path
        # keyed by the name models call each tool by (an MCP tool's differs from its pipeline name)
        self.specs = {env.tools[name].name: env.tools[name] for name in task.tools}
        # only tools can attach images, so a step without tools never asks whether its model takes them
        self.tool_context = replace(env.tool_context, model=task.model,
                                    model_accepts_images=bool(self.specs) and accepts_images(task.model))
        system = SYSTEM_PROMPT + (f"\n\n{task.system.strip()}" if task.system else "")
        self.session: Session = open_session(task.model, system, list(self.specs.values()))
        self.schema = output_schema(task.output)
        self.tool_calls = 0
        self.session.add_user(build_prompt(task))

    async def _step(self, allow_tools: bool) -> ModelResponse:
        has_tools = bool(self.specs) and allow_tools
        schema = None if (has_tools and not self.session.tools_with_schema) else self.schema
        started = time.time()
        for attempt in range(3):
            try:
                resp = await self.session.step(allow_tools=has_tools, schema=schema)
                break
            except TruncatedOutput as exc:
                self.env.usage.add(self.task.model, exc.usage)
                self.env.log.event("truncated_output", path=self.path, attempt=attempt, error=str(exc),
                                   output_tokens=exc.usage.output_tokens, text_start=exc.text[:1000],
                                   text_end=exc.text[-1000:])
                if attempt == 2:
                    raise
                self.session.add_user(TRUNCATED_PROMPT)
        self.env.usage.add(self.task.model, resp.usage)
        self.env.log.event("model_call", path=self.path, model=self.task.model,
                           seconds=round(time.time() - started, 2), stop=resp.stop_reason,
                           tool_calls=[c.name for c in resp.tool_calls],
                           input_tokens=resp.usage.input_tokens,
                           output_tokens=resp.usage.output_tokens, text=resp.text[:2000])
        return resp

    async def answer(self) -> Any:
        """Run tool turns, then obtain a valid final answer."""
        resp: ModelResponse | None = None
        for turn in range(self.task.max_turns):
            resp = await self._step(allow_tools=turn < self.task.max_turns - 1)
            if not resp.tool_calls:
                break
            self.tool_calls += len(resp.tool_calls)
            results = await asyncio.gather(*[_call_tool(self.env, self.tool_context, self.specs, c, self.path)
                                             for c in resp.tool_calls])
            self.session.add_tool_results(list(results))
        assert resp is not None
        if not resp.structured:
            self.session.add_user(FINALIZE_PROMPT)
            resp = await self._step(allow_tools=False)
        for attempt in range(self.task.retries + 1):
            value, problems = parse_answer(resp.text, self.task.output)
            if not problems:
                return value
            self.env.log.event("invalid_answer", path=self.path, attempt=attempt, problems=problems)
            if attempt == self.task.retries:
                raise StepFailed(
                    f"answer did not match the output type after {attempt + 1} tries: "
                    + "; ".join(problems[:5])
                )
            self.session.add_user(
                "Your answer does not have the required structure:\n- " + "\n- ".join(problems[:10])
                + "\nGive the corrected final answer."
            )
            resp = await self._step(allow_tools=False)
        raise AssertionError("unreachable")

    def revise(self, failures: list[str]) -> None:
        self.session.add_user(
            "Your answer was checked and did not pass:\n- " + "\n- ".join(failures)
            + "\nFix the problems (use your tools if needed) and give a corrected final answer."
        )


async def run_task(env: AgentEnv, task: AgentTask, path: str) -> tuple[Any, Conversation]:
    """Run an agent task without checks."""
    conv = Conversation(env, task, path)
    try:
        return await conv.answer(), conv
    finally:
        env.log.event("transcript", path=path, model=task.model, messages=conv.session.transcript())


async def run_agent_step(env: AgentEnv, step: AgentStep, inputs: dict[str, Any], model: str,
                         scope: dict[str, Any], path: str) -> Any:
    task = AgentTask(step.instruction, inputs, step.output, model, step.tools, step.system,
                     step.max_turns, step.retries)
    conv = Conversation(env, task, path)
    try:
        for attempt in range(1, step.max_attempts + 1):
            value = await conv.answer()
            failures = await run_checks(env, step, value, scope, model, path, attempt)
            if not failures:
                env.log.event("agent_done", path=path, attempts=attempt, tool_calls=conv.tool_calls)
                return value
            env.log.event("checks_failed", path=path, attempt=attempt, failures=failures)
            env.log.say(f"    {path}: {len(failures)} check(s) failed (attempt {attempt}/"
                        f"{step.max_attempts}): {failures[0][:160]}")
            if attempt == step.max_attempts:
                raise StepFailed(f"checks still failing after {attempt} attempts: "
                                 + " | ".join(failures))
            conv.revise(failures)
    finally:
        env.log.event("transcript", path=path, model=model, messages=conv.session.transcript())
    raise AssertionError("unreachable")


# -------------------------------------------------------------------------- checks
def _normalize_check_result(result: Any) -> list[str]:
    if result is None or result is True:
        return []
    if result is False:
        return ["check failed"]
    if isinstance(result, str):
        return [result] if result else []
    if isinstance(result, list | tuple):
        return [str(r) for r in result if r]
    raise StepFailed(f"a check function returned {type(result).__name__}; expected a list of problems")


async def run_checks(env: AgentEnv, step: AgentStep, value: Any, scope: dict[str, Any],
                     model: str, path: str, attempt: int) -> list[str]:
    check_scope = {**scope, "output": value}
    failures: list[str] = []
    for i, check in enumerate(step.check):
        if isinstance(check, ExprCheck):
            if not check.expr.evaluate(check_scope):
                failures.append(check.message or f"condition not met: {check.expr.source}")
        elif isinstance(check, FunctionCheck):
            fn = load_function(check.function, env.base_dir)
            kwargs = {k: b.resolve(check_scope) for k, b in check.inputs.items()}
            if "workspace" in inspect.signature(fn).parameters and "workspace" not in kwargs:
                kwargs["workspace"] = str(env.tool_context.workspace)
            failures.extend(_normalize_check_result(await call_function(fn, kwargs, value)))
        elif isinstance(check, ReviewCheck):
            inputs = {"output": value, **{k: b.resolve(check_scope) for k, b in check.inputs.items()}}
            reviewer = env.resolve_model(check.model or env.reviewer_model or model)
            task = AgentTask(check.instruction, inputs, REVIEW_OUTPUT, reviewer, check.tools,
                             REVIEW_SYSTEM, check.max_turns, 2)
            verdict, _ = await run_task(env, task, f"{path}/review{i}#{attempt}")
            env.log.event("review", path=path, reviewer=reviewer, **verdict)
            if not verdict["approved"]:
                failures.append(f"reviewer: {verdict['feedback']}")
    return failures

