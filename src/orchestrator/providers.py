"""Model providers.

Models are named ``provider:model``, e.g. ``anthropic:claude-sonnet-5-5``, ``openai:gpt-5``,
``lmstudio:qwen/qwen4-35b-a3b``. Two client implementations cover every provider:

- :class:`AnthropicSession` — the Anthropic Messages API
- :class:`OpenAISession` — the OpenAI Chat Completions API, used for any OpenAI-compatible server
  (LM Studio, vLLM, Ollama, Hugging Face router, ...)
- :class:`OpenAIResponsesSession` — the OpenAI Responses API, used only for ``openai:`` (api.openai.com),
  whose newer models reject function tools on Chat Completions while reasoning

Built-in providers are listed in :data:`BUILTIN_PROVIDERS`. More OpenAI-compatible endpoints can be
added in ``~/.config/orchestrator/providers.yaml`` (or the file named by ``ORCHESTRATOR_PROVIDERS``)::

    tensor01:
      base_url: http://tensor01.dartmouth.edu:8000/v1
      api_key_env: TENSOR01_KEY     # optional
      tools_with_schema: false      # whether the server accepts tools and a JSON schema together
      images: {my-vision-model: true}  # optional: which models accept images (see accepts_images)
"""

from __future__ import annotations

import dataclasses
import json
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml

from .tools import ToolSpec
from .tools.images import encoded_image


class ProviderError(RuntimeError):
    """The model endpoint failed or returned something unusable."""


class TruncatedOutput(ProviderError):
    """The model stopped at its output token limit. Nothing was added to the conversation, so the
    request can be retried (models occasionally run away). ``text`` is what came back before the cut."""

    def __init__(self, message: str, usage: Usage, text: str = ""):
        super().__init__(message)
        self.usage = usage
        self.text = text


_WHILE_THINKING = " while thinking, before any text"


def anthropic_truncation(model: str, limit: int, message: Any, usage: Usage) -> TruncatedOutput:
    """The error for an Anthropic reply that stopped at ``limit`` output tokens, with its text. A
    reply cut inside its thinking has no text, and the message says so."""
    text = "".join(b.text for b in message.content if b.type == "text")
    thinking = not text and any(b.type in ("thinking", "redacted_thinking") for b in message.content)
    return TruncatedOutput(f"{model} hit the output token limit ({limit})"
                           + (_WHILE_THINKING if thinking else ""), usage, text)


def openai_truncation(model: str, message: Any, usage: Usage) -> TruncatedOutput:
    """The error for a Chat Completions reply that stopped at the length limit, with its text. A reply
    cut while reasoning has no text but reasoning in ``reasoning_content`` (LM Studio) or
    ``reasoning``, and the message says so."""
    text = message.content or ""
    extra = message.model_extra or {}
    thinking = not text and any(extra.get(k) for k in ("reasoning_content", "reasoning"))
    return TruncatedOutput(f"{model} hit its output token limit" + (_WHILE_THINKING if thinking else ""),
                           usage, text)


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    kind: str  # "anthropic" | "openai"
    base_url: str | None = None
    api_key_env: str | None = None
    default_api_key: str | None = None  # for local servers that ignore the key
    tools_with_schema: bool = True  # can one request carry both tools and an output schema?
    headers: dict[str, str] = field(default_factory=dict)  # sent with every request
    images: dict[str, bool] = field(default_factory=dict)  # model name -> accepts images


BUILTIN_PROVIDERS: dict[str, ProviderConfig] = {
    "anthropic": ProviderConfig("anthropic", "anthropic", api_key_env="ANTHROPIC_API_KEY"),
    "openai": ProviderConfig("openai", "openai", api_key_env="OPENAI_API_KEY"),
    "lmstudio": ProviderConfig(
        "lmstudio", "openai",
        base_url=os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
        default_api_key="lm-studio", tools_with_schema=False,
    ),
    "ollama": ProviderConfig(
        "ollama", "openai",
        base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        default_api_key="ollama", tools_with_schema=False,
    ),
    "vllm": ProviderConfig(
        "vllm", "openai",
        base_url=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
        api_key_env="VLLM_API_KEY", default_api_key="vllm", tools_with_schema=False,
    ),
    "hf": ProviderConfig(
        "hf", "openai", base_url="https://router.huggingface.co/v1", api_key_env="HF_TOKEN",
        tools_with_schema=False,
    ),
}


def _config_file() -> Path:
    env = os.environ.get("ORCHESTRATOR_PROVIDERS")
    if env:
        return Path(env)
    return Path.home() / ".config" / "orchestrator" / "providers.yaml"


def provider_configs() -> dict[str, ProviderConfig]:
    configs = dict(BUILTIN_PROVIDERS)
    path = _config_file()
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
        if not isinstance(data, dict):
            raise ProviderError(f"{path} must map provider names to settings")
        for name, raw in data.items():
            configs[name] = _configured_provider(path, name, raw, configs.get(name))
    return configs


_PROVIDER_KEYS = {"kind", "base_url", "api_key_env", "api_key", "tools_with_schema", "headers", "images"}


def _configured_provider(path: Path, name: str, raw: Any, builtin: ProviderConfig | None) -> ProviderConfig:
    """A provider from the config file. An entry named like a built-in provider changes only the
    settings it gives (for example ``hf: {headers: {X-HF-Bill-To: my-org}}``); any other entry
    defines a new OpenAI-compatible server and needs a base_url."""
    if not isinstance(raw, dict):
        raise ProviderError(f"{path}: provider '{name}' must be a mapping of settings")
    unknown = set(raw) - _PROVIDER_KEYS
    if unknown:
        raise ProviderError(f"{path}: provider '{name}' has unknown settings {sorted(unknown)}")
    headers = raw.get("headers", {})
    if not isinstance(headers, dict) or not all(isinstance(v, str) for v in headers.values()):
        raise ProviderError(f"{path}: provider '{name}': headers must map names to strings")
    images = raw.get("images", {})
    if not isinstance(images, dict) or not all(isinstance(v, bool) for v in images.values()):
        raise ProviderError(f"{path}: provider '{name}': images must map model names to true or false")
    if builtin is not None:
        changes: dict[str, Any] = {k: raw[k] for k in ("kind", "base_url", "api_key_env") if k in raw}
        if "api_key" in raw:
            changes["default_api_key"] = raw["api_key"]
        if "tools_with_schema" in raw:
            changes["tools_with_schema"] = bool(raw["tools_with_schema"])
        if headers:
            changes["headers"] = {**builtin.headers, **headers}
        if images:
            changes["images"] = {**builtin.images, **images}
        return dataclasses.replace(builtin, **changes)
    if "base_url" not in raw:
        raise ProviderError(f"{path}: provider '{name}' needs a base_url")
    return ProviderConfig(
        name, raw.get("kind", "openai"), base_url=raw["base_url"],
        api_key_env=raw.get("api_key_env"), default_api_key=raw.get("api_key", "none"),
        tools_with_schema=bool(raw.get("tools_with_schema", False)), headers=dict(headers),
        images=dict(images),
    )


def split_model(model: str) -> tuple[str, str]:
    provider, _, name = model.partition(":")
    if not name:
        raise ProviderError(f"model '{model}' must be written provider:model")
    return provider, name


def known_provider(name: str) -> bool:
    return name in provider_configs()


def _context_hint(provider: str, model: str, error: str) -> str:
    """Advice for a request that did not fit the model's context window, or nothing."""
    if not any(s in error.lower() for s in ("context size", "context length", "context window",
                                            "maximum context")):
        return ""
    hint = ("\n  The request did not fit the model's context window. Shorten the step's inputs, or "
            "give the model a larger window")
    if provider == "lmstudio":
        hint += (f": LM Studio loads models with a small window by default, shared by its parallel "
                 f"requests. Reload it with, for example, `lms load {model} -c 65536`.")
    return hint + "."


def _lmstudio_models(config: ProviderConfig) -> list[dict[str, Any]] | None:
    """LM Studio's model list (``/api/v0/models``: id, type, state), or None if it is unreachable."""
    try:
        return httpx.get((config.base_url or "").removesuffix("/v1") + "/api/v0/models",
                         timeout=3).json()["data"]
    except (httpx.HTTPError, KeyError, ValueError):
        return None


def local_model() -> str | None:
    """The LM Studio chat model to use, as ``lmstudio:<id>``, or None if LM Studio is not serving one.
    A loaded model is preferred; otherwise the first one LM Studio can load. Embedding models are
    skipped."""
    models = _lmstudio_models(provider_configs()["lmstudio"])
    if models is None:
        return None
    chat = [m for m in models if m.get("type") in ("llm", "vlm")]
    chat.sort(key=lambda m: m.get("state") != "loaded")
    return f"lmstudio:{chat[0]['id']}" if chat else None


def accepts_images(model: str) -> bool:
    """Whether ``provider:model`` takes images as input. The provider's ``images`` setting decides
    when it names the model; otherwise Anthropic and OpenAI models do, LM Studio models do when
    LM Studio lists them as type ``vlm``, and other OpenAI-compatible models are assumed not to."""
    provider, name = split_model(model)
    config = provider_configs().get(provider)
    if config is None:
        return False
    if name in config.images:
        return config.images[name]
    if config.kind == "anthropic" or (config.name == "openai" and config.base_url is None):
        return True
    if config.name == "lmstudio":
        return any(m.get("id") == name and m.get("type") == "vlm" for m in _lmstudio_models(config) or [])
    return False


# --------------------------------------------------------------------- responses
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | None
    error: str | None = None  # set when the arguments were not valid JSON


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.calls += other.calls

    def as_dict(self) -> dict[str, int]:
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens}


@dataclass
class ModelResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    usage: Usage
    structured: bool = False  # the text was produced under the output schema


@dataclass
class ToolResult:
    call: ToolCall
    content: str
    is_error: bool = False
    images: list[Path] = field(default_factory=list)  # sent to the model after the results


# ---------------------------------------------------------------------- sessions
class Session(ABC):
    """One conversation with one model. Keeps the provider's native message history."""

    def __init__(self, config: ProviderConfig, model: str, system: str, tools: list[ToolSpec]):
        self.config = config
        self.model = model
        self.system = system
        self.tools = tools
        self.usage = Usage()

    @property
    def tools_with_schema(self) -> bool:
        return self.config.tools_with_schema

    @abstractmethod
    def add_user(self, text: str, images: Sequence[Path] = ()) -> None:
        """Add a user message, with ``images`` (files) shown after the text."""

    @abstractmethod
    def add_tool_results(self, results: list[ToolResult]) -> None:
        """Add a round of tool results, then a user message with the images they attached (if any)."""

    @abstractmethod
    async def step(self, *, allow_tools: bool, schema: dict[str, Any] | None) -> ModelResponse:
        """Ask the model for its next turn. With ``schema`` the reply text is constrained to it."""

    @abstractmethod
    def transcript(self) -> list[dict[str, Any]]:
        """The conversation so far as JSON-serializable dicts (for the run log)."""


def _image_blocks(paths: Sequence[Path], image_block: Any, label: str) -> list[dict[str, Any]]:
    """Each image as a line of text naming it (``label`` says where it came from) and the image.
    ``image_block(media_type, base64_data)`` is the provider's format."""
    blocks: list[dict[str, Any]] = []
    for path in paths:
        blocks += [{"type": "text", "text": f"Image {path.name} ({label}):"},
                   image_block(*encoded_image(path))]
    return blocks


def _images_message(results: list[ToolResult], image_block: Any) -> dict[str, Any] | None:
    """A user message showing every image the results attached, in order, each after a line naming
    it; None if there are none."""
    blocks = _image_blocks([p for r in results for p in r.images], image_block, "attached by a tool above")
    return {"role": "user", "content": blocks} if blocks else None


def _image_data_omitted(block: Any) -> Any:
    """A message content block with any base64 image data replaced by its length (for the run log)."""
    if not isinstance(block, dict):
        return block
    if block.get("type") == "image" and block.get("source", {}).get("type") == "base64":
        data = block["source"]["data"]
        return {**block, "source": {**block["source"], "data": f"<{len(data)} base64 chars>"}}
    if block.get("type") == "input_image":
        url = block["image_url"]
        return {**block, "image_url": url.split(",", 1)[0] + f",<{len(url)} chars>"}
    if block.get("type") == "image_url":
        url = block["image_url"]["url"]
        return {**block, "image_url": {"url": url.split(",", 1)[0] + f",<{len(url)} chars>"}}
    return block


def _api_error(config: ProviderConfig, model: str, exc: Any) -> ProviderError:
    """The provider error for a failed OpenAI-style API call."""
    detail = getattr(exc, "body", None) or getattr(exc, "message", "")
    return ProviderError(f"{config.name} API error ({model}): {exc} {detail}"
                         + _context_hint(config.name, model, f"{exc} {detail}"))


def _tool_call(call_id: str, name: str, arguments: str | None) -> ToolCall:
    """A tool call whose arguments arrive as a JSON string."""
    try:
        return ToolCall(call_id, name, json.loads(arguments or "{}"))
    except json.JSONDecodeError as exc:
        return ToolCall(call_id, name, None, f"invalid JSON arguments: {exc}")


def _redacted(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages for the run log: image data and encrypted reasoning replaced by their lengths."""
    out = []
    for m in messages:
        m = dict(m)
        if isinstance(m.get("content"), list):
            m["content"] = [_image_data_omitted(b) for b in m["content"]]
        if isinstance(m.get("encrypted_content"), str):
            m["encrypted_content"] = f"[encrypted reasoning: {len(m['encrypted_content'])} chars]"
        out.append(m)
    return out


def _api_key(config: ProviderConfig) -> str | None:
    if config.api_key_env and os.environ.get(config.api_key_env):
        return os.environ[config.api_key_env]
    return config.default_api_key


_clients: dict[tuple[str, int], Any] = {}


def _client(config: ProviderConfig) -> Any:
    """One async client per provider per event loop (async clients cannot cross loops)."""
    import asyncio

    key = (config.name, id(asyncio.get_running_loop()))
    if key not in _clients:
        if config.kind == "anthropic":
            import anthropic

            key_value = _api_key(config)
            _clients[key] = anthropic.AsyncAnthropic(
                **({"api_key": key_value} if key_value else {}), max_retries=4, timeout=900,
                default_headers=config.headers or None,
            )
        else:
            import openai

            key_value = _api_key(config)
            if key_value is None:
                raise ProviderError(
                    f"provider '{config.name}' needs an API key in ${config.api_key_env}"
                )
            _clients[key] = openai.AsyncOpenAI(
                api_key=key_value, base_url=config.base_url, max_retries=4, timeout=900,
                default_headers=config.headers or None,
            )
    return _clients[key]


class AnthropicSession(Session):
    MAX_TOKENS = 64000

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.messages: list[dict[str, Any]] = []

    def add_user(self, text: str, images: Sequence[Path] = ()) -> None:
        self.messages.append({"role": "user", "content": [{"type": "text", "text": text}, *_image_blocks(
            images, self._image_block, "attached")] if images else text})

    @staticmethod
    def _image_block(media_type: str, data: str) -> dict[str, Any]:
        return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}

    def add_tool_results(self, results: list[ToolResult]) -> None:
        self.messages.append({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": r.call.id, "content": r.content,
                         **({"is_error": True} if r.is_error else {})} for r in results],
        })
        images = _images_message(results, self._image_block)
        if images:
            self.messages.append(images)

    async def step(self, *, allow_tools: bool, schema: dict[str, Any] | None) -> ModelResponse:
        import anthropic

        kwargs: dict[str, Any] = {
            "model": self.model, "max_tokens": self.MAX_TOKENS, "system": self.system,
            "messages": self.messages,
        }
        if self.tools:
            # Tool definitions stay in every request once used; 'none' stops further calls.
            kwargs["tools"] = [{"name": t.name, "description": t.description,
                                "input_schema": t.parameters, "strict": t.strict} for t in self.tools]
            kwargs["tool_choice"] = {"type": "auto" if allow_tools else "none"}
        if schema is not None:
            kwargs["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        try:
            async with _client(self.config).messages.stream(**kwargs) as stream:
                message = await stream.get_final_message()
        except anthropic.APIError as exc:
            raise ProviderError(f"Anthropic API error ({self.model}): {exc}") from exc
        usage = Usage(message.usage.input_tokens, message.usage.output_tokens, 1)
        self.usage.add(usage)
        if message.stop_reason == "refusal":
            raise ProviderError(f"{self.model} declined the request (refusal)")
        if message.stop_reason == "max_tokens":
            raise anthropic_truncation(self.model, self.MAX_TOKENS, message, usage)
        self.messages.append({"role": "assistant", "content": message.content})
        text = "".join(b.text for b in message.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in message.content if b.type == "tool_use"]
        return ModelResponse(text, calls, message.stop_reason or "", usage,
                             structured=schema is not None and not calls)

    def transcript(self) -> list[dict[str, Any]]:
        out = []
        for m in self.messages:
            content = m["content"]
            if isinstance(content, list):
                content = [b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else b
                           for b in content]
                content = [_image_data_omitted(b) for b in content if b.get("type") != "thinking"]
            out.append({"role": m["role"], "content": content})
        return out


class OpenAISession(Session):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": self.system}]

    def add_user(self, text: str, images: Sequence[Path] = ()) -> None:
        self.messages.append({"role": "user", "content": [{"type": "text", "text": text}, *_image_blocks(
            images, self._image_block, "attached")] if images else text})

    @staticmethod
    def _image_block(media_type: str, data: str) -> dict[str, Any]:
        return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}

    def add_tool_results(self, results: list[ToolResult]) -> None:
        for r in results:
            self.messages.append({"role": "tool", "tool_call_id": r.call.id,
                                  "content": ("ERROR: " if r.is_error else "") + r.content})
        images = _images_message(results, self._image_block)
        if images:
            self.messages.append(images)

    async def step(self, *, allow_tools: bool, schema: dict[str, Any] | None) -> ModelResponse:
        import openai

        kwargs: dict[str, Any] = {"model": self.model, "messages": self.messages}
        if self.tools and allow_tools:
            kwargs["tools"] = [{"type": "function", "function": {**t.definition(), "strict": t.strict}}
                               for t in self.tools]
        if schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "strict": True, "schema": schema},
            }
        try:
            completion = await _client(self.config).chat.completions.create(**kwargs)
        except openai.APIError as exc:
            raise _api_error(self.config, self.model, exc) from exc
        if not completion.choices:
            raise ProviderError(f"{self.config.name} returned no choices ({self.model})")
        choice = completion.choices[0]
        u = completion.usage
        usage = Usage(u.prompt_tokens if u else 0, u.completion_tokens if u else 0, 1)
        self.usage.add(usage)
        if choice.finish_reason == "length":
            raise openai_truncation(self.model, choice.message, usage)
        message = choice.message
        calls = [_tool_call(tc.id, tc.function.name, tc.function.arguments)
                 for tc in message.tool_calls or []]
        entry: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
        if message.tool_calls:
            entry["tool_calls"] = [tc.model_dump(exclude_none=True) for tc in message.tool_calls]
        self.messages.append(entry)
        return ModelResponse(message.content or "", calls, choice.finish_reason or "", usage,
                             structured=schema is not None and not calls)

    def transcript(self) -> list[dict[str, Any]]:
        return _redacted(self.messages)


class OpenAIResponsesSession(Session):
    """The OpenAI Responses API (stateless: the whole conversation is sent each turn)."""

    MAX_OUTPUT_TOKENS: int | None = None  # no limit unless set

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.items: list[dict[str, Any]] = []

    def add_user(self, text: str, images: Sequence[Path] = ()) -> None:
        self.items.append({"role": "user", "content": [{"type": "input_text", "text": text}, *(
            {**b, "type": "input_text"} if b["type"] == "text" else b
            for b in _image_blocks(images, self._image_block, "attached"))] if images else text})

    @staticmethod
    def _image_block(media_type: str, data: str) -> dict[str, Any]:
        return {"type": "input_image", "image_url": f"data:{media_type};base64,{data}", "detail": "auto"}

    def add_tool_results(self, results: list[ToolResult]) -> None:
        for r in results:
            self.items.append({"type": "function_call_output", "call_id": r.call.id,
                               "output": ("ERROR: " if r.is_error else "") + r.content})
        images = _images_message(results, self._image_block)
        if images:
            images["content"] = [{**b, "type": "input_text"} if b["type"] == "text" else b
                                 for b in images["content"]]
            self.items.append(images)

    async def step(self, *, allow_tools: bool, schema: dict[str, Any] | None) -> ModelResponse:
        import openai

        # Nothing is stored at OpenAI; encrypted reasoning items are sent back so reasoning carries over.
        kwargs: dict[str, Any] = {"model": self.model, "instructions": self.system, "input": self.items,
                                  "store": False, "include": ["reasoning.encrypted_content"]}
        if self.MAX_OUTPUT_TOKENS:
            kwargs["max_output_tokens"] = self.MAX_OUTPUT_TOKENS
        if self.tools and allow_tools:
            kwargs["tools"] = [{"type": "function", "strict": t.strict, **t.definition()}
                               for t in self.tools]
        if schema is not None:
            kwargs["text"] = {"format": {"type": "json_schema", "name": "output", "strict": True,
                                         "schema": schema}}
        try:
            response = await _client(self.config).responses.create(**kwargs)
        except openai.APIError as exc:
            raise _api_error(self.config, self.model, exc) from exc
        u = response.usage
        usage = Usage(u.input_tokens if u else 0, u.output_tokens if u else 0, 1)
        self.usage.add(usage)
        if response.status == "incomplete":
            reason = response.incomplete_details.reason if response.incomplete_details else None
            if reason == "max_output_tokens":
                raise TruncatedOutput(f"{self.model} hit its output token limit", usage,
                                      response.output_text)
            raise ProviderError(
                f"{self.config.name} returned an incomplete response ({self.model}): {reason}")
        if response.status == "failed":
            raise ProviderError(f"{self.config.name} response failed ({self.model}): {response.error}")
        calls = [_tool_call(item.call_id, item.name, item.arguments)
                 for item in response.output if item.type == "function_call"]
        self.items += [item.model_dump(exclude_none=True) for item in response.output]
        return ModelResponse(response.output_text, calls, response.status or "", usage,
                             structured=schema is not None and not calls)

    def transcript(self) -> list[dict[str, Any]]:
        return [{"role": "system", "content": self.system}, *_redacted(self.items)]


def open_session(model: str, system: str, tools: list[ToolSpec]) -> Session:
    provider, name = split_model(model)
    configs = provider_configs()
    if provider not in configs:
        raise ProviderError(f"unknown provider '{provider}' (known: {', '.join(sorted(configs))})")
    config = configs[provider]
    if config.kind == "anthropic":
        cls: type[Session] = AnthropicSession
    elif config.name == "openai" and config.base_url is None:
        cls = OpenAIResponsesSession  # the real api.openai.com
    else:
        cls = OpenAISession
    return cls(config, name, system, tools)


@dataclass
class UsageTotals:
    by_model: dict[str, Usage] = field(default_factory=dict)

    def add(self, model: str, usage: Usage) -> None:
        self.by_model.setdefault(model, Usage()).add(usage)

    def as_dict(self) -> dict[str, dict[str, int]]:
        return {k: v.as_dict() for k, v in self.by_model.items()}
