"""Provider configuration from the user's providers.yaml (real files, no network)."""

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
