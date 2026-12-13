"""Provider configuration from the user's providers.yaml (real files), finding a local model, and how
a reply cut at the output token limit is reported (recorded real replies)."""

import json
from pathlib import Path

import pytest

from orchestrator.providers import BUILTIN_PROVIDERS, ProviderError, provider_configs


def write_config(tmp_path, monkeypatch, text):
    path = tmp_path / "providers.yaml"
    path.write_text(text)
    monkeypatch.setenv("ORCHESTRATOR_PROVIDERS", str(path))


def test_entry_named_like_a_builtin_changes_only_what_it_gives(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, "hf:\n  headers: {X-HF-Bill-To: my-lab}\n")
    hf = provider_configs()["hf"]
    print(hf)
    assert hf.headers == {"X-HF-Bill-To": "my-lab"}
    assert hf.base_url == BUILTIN_PROVIDERS["hf"].base_url
    assert hf.api_key_env == "HF_TOKEN" and hf.tools_with_schema is False
    assert BUILTIN_PROVIDERS["hf"].headers == {}  # the built-in itself is untouched


def test_new_entry_defines_a_server(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, """
gpu:
  base_url: http://gpu.example.edu:8000/v1
  api_key_env: GPU_KEY
  headers: {X-Team: lab}
""")
    gpu = provider_configs()["gpu"]
    assert (gpu.kind, gpu.base_url, gpu.api_key_env, gpu.headers) == (
        "openai", "http://gpu.example.edu:8000/v1", "GPU_KEY", {"X-Team": "lab"})


@pytest.mark.parametrize("text, message", [
    ("gpu: {api_key_env: K}\n", "needs a base_url"),
    ("hf: {header: {a: b}}\n", "unknown settings"),
    ("hf: {headers: {a: 1}}\n", "headers must map names to strings"),
    ("hf: just-a-string\n", "must be a mapping"),
])
def test_bad_entries_are_reported(tmp_path, monkeypatch, text, message):
    write_config(tmp_path, monkeypatch, text)
    with pytest.raises(ProviderError, match=message):
        provider_configs()


def test_local_model_is_none_when_lm_studio_is_not_serving(tmp_path, monkeypatch):
    from orchestrator.providers import local_model
    write_config(tmp_path, monkeypatch, "lmstudio: {base_url: 'http://127.0.0.1:9/v1'}\n")
    assert local_model() is None


def test_local_model_names_a_chat_model_from_lm_studio():
    import httpx

    from orchestrator.providers import local_model
    base = BUILTIN_PROVIDERS["lmstudio"].base_url.removesuffix("/v1")
    try:
        served = httpx.get(base + "/api/v0/models", timeout=3).json()["data"]
    except (httpx.HTTPError, KeyError, ValueError):
        pytest.skip("LM Studio is not running")
    chat = [m["id"] for m in served if m.get("type") in ("llm", "vlm")]
    found = local_model()
    print(served, found)
    if not chat:
        assert found is None
    else:
        assert found in {f"lmstudio:{c}" for c in chat}
        assert "embed" not in found


def test_context_errors_say_how_to_fix_them():
    from orchestrator.providers import _context_hint
    lm = _context_hint("lmstudio", "qwen/q", 'Error code: 400 {"message":"Context size has been exceeded."}')
    print(lm)
    assert "lms load qwen/q -c 65536" in lm
    other = _context_hint("openai", "gpt", "This model's maximum context length is 128000 tokens")
    assert "larger window" in other and "lms" not in other
    assert _context_hint("lmstudio", "qwen/q", "rate limited") == ""


# ------------------------------------------------------------------ replies cut at the token limit
REPLIES = Path(__file__).parent / "fixtures" / "anthropic_truncated_replies.json"


def test_an_anthropic_reply_cut_while_thinking_says_so():
    """Recorded real replies of claude-haiku-5-5 at max_tokens 30 (the live truncation test): one was
    cut inside its thinking block, so it has no text at all; the error must say so rather than leave
    the record with an unexplained empty text."""
    from anthropic.types import Message

    from orchestrator.providers import Usage, anthropic_truncation

    replies = json.loads(REPLIES.read_text())
    thinking = Message.model_validate(replies["thinking_only"])
    assert [b.type for b in thinking.content] == ["thinking"] and thinking.stop_reason == "max_tokens"
    cut = anthropic_truncation("claude-haiku-5-5", 30, thinking, Usage(10, 30, 1))
    print(cut, repr(cut.text))
    assert cut.text == "" and "while thinking, before any text" in str(cut)
    texted = Message.model_validate(replies["text"])
    cut = anthropic_truncation("claude-haiku-5-5", 30, texted, Usage(10, 30, 1))
    print(cut, repr(cut.text))
    assert cut.text.startswith('{"essay": "Lighthouses') and "thinking" not in str(cut)
    assert str(cut) == "claude-haiku-5-5 hit the output token limit (30)"


def test_an_openai_compatible_reply_cut_while_reasoning_says_so():
    """A recorded real reply of LM Studio at max_tokens 20: finish_reason length, empty content, and
    the reasoning in reasoning_content. The error must say it was cut while thinking; a reply with
    text keeps the plain message."""
    from openai.types.chat import ChatCompletion

    from orchestrator.providers import Usage, openai_truncation

    reply = json.loads((Path(__file__).parent / "fixtures" / "lmstudio_truncated_reply.json").read_text())
    completion = ChatCompletion.model_validate(reply["reasoning_only"])
    choice = completion.choices[0]
    assert choice.finish_reason == "length" and choice.message.content == ""
    cut = openai_truncation("qwen/qwen4-35b-a3b", choice.message, Usage(32, 20, 1))
    print(cut, repr(cut.text))
    assert str(cut) == "qwen/qwen4-35b-a3b hit its output token limit while thinking, before any text"
    assert cut.text == "" and cut.usage.output_tokens == 20
    texted = choice.message.model_copy(update={"content": "17 x 23 = 391"})
    cut = openai_truncation("qwen/qwen4-35b-a3b", texted, Usage(32, 20, 1))
    assert str(cut) == "qwen/qwen4-35b-a3b hit its output token limit" and cut.text == "17 x 23 = 391"
