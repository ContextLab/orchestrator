from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path

import httpx
import pytest

from orchestrator import load_pipeline

FIXTURES = Path(__file__).parent / "fixtures"
LMSTUDIO_MODEL = os.environ.get("ORCHESTRATOR_TEST_LMSTUDIO_MODEL", "qwen/qwen4-35b-a3b")


@pytest.fixture
def write_pipeline(tmp_path):
    """Write YAML text to a pipeline file next to a copy of the helper functions; return a Pipeline."""
    (tmp_path / "helpers.py").write_text((FIXTURES / "helpers.py").read_text())

    def write(text: str, name: str = "pipeline.yaml"):
        path = tmp_path / name
        path.write_text(textwrap.dedent(text))
        return load_pipeline(path)

    return write


def _lmstudio_has_model() -> bool:
    base = os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
    try:
        models = httpx.get(f"{base}/models", timeout=3).json()["data"]
    except (httpx.HTTPError, KeyError, ValueError):
        return False
    return any(m["id"] == LMSTUDIO_MODEL for m in models)


def _keychain(service: str) -> str | None:
    try:
        out = subprocess.run(["security", "find-generic-password", "-s", service, "-w"],
                             capture_output=True, text=True, timeout=5)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


@pytest.fixture(scope="session")
def lmstudio_model() -> str:
    if not _lmstudio_has_model():
        pytest.skip(f"LM Studio is not serving {LMSTUDIO_MODEL}")
    return f"lmstudio:{LMSTUDIO_MODEL}"


@pytest.fixture(scope="session")
def anthropic_model() -> str:
    """Live Anthropic tests use ANTHROPIC_API_KEY (or, on macOS, the keychain item
    'anthropic-api-key')."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        key = _keychain("anthropic-api-key")
        if not key:
            pytest.skip("no Anthropic API key")
        os.environ["ANTHROPIC_API_KEY"] = key
    return "anthropic:claude-haiku-5-5"


@pytest.fixture(scope="session")
def openai_model() -> str:
    if not os.environ.get("OPENAI_API_KEY"):
        key = _keychain("openai-api-key")
        if not key:
            pytest.skip("no OpenAI API key")
        os.environ["OPENAI_API_KEY"] = key
    try:
        resp = httpx.get("https://api.openai.com/v1/models", timeout=10,
                         headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
    except httpx.HTTPError as exc:
        pytest.skip(f"OpenAI unreachable: {exc}")
    if resp.status_code == 401:
        pytest.skip("the OpenAI API key was rejected (401)")
    return "openai:" + os.environ.get("ORCHESTRATOR_TEST_OPENAI_MODEL", "gpt-6-luna")


@pytest.fixture(scope="session")
def hf_model() -> str:
    """Live Hugging Face router tests use HF_TOKEN (or the keychain item 'huggingface-token'). Billing
    to an organization comes from the user's own providers.yaml (hf: {headers: {X-HF-Bill-To: org}});
    the test skips when the account has no inference credit."""
    from orchestrator.providers import provider_configs

    if not os.environ.get("HF_TOKEN"):
        key = _keychain("huggingface-token")
        if not key:
            pytest.skip("no Hugging Face token")
        os.environ["HF_TOKEN"] = key
    model = os.environ.get("ORCHESTRATOR_TEST_HF_MODEL", "Qwen/Qwen3-235B-A22B-Instruct-2507")
    headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}", **provider_configs()["hf"].headers}
    try:
        resp = httpx.post("https://router.huggingface.co/v1/chat/completions", timeout=60, headers=headers,
                          json={"model": model, "max_tokens": 1,
                                "messages": [{"role": "user", "content": "Say OK"}]})
    except httpx.HTTPError as exc:
        pytest.skip(f"Hugging Face router unreachable: {exc}")
    if resp.status_code in (401, 402, 403):
        pytest.skip(f"Hugging Face router refused the request ({resp.status_code}): {resp.text[:200]}")
    return f"hf:{model}"


@pytest.fixture(scope="session")
def lmstudio_vision_model() -> str:
    """A vision model (type 'vlm') loaded in LM Studio."""
    base = os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1").removesuffix("/v1")
    try:
        models = httpx.get(f"{base}/api/v0/models", timeout=3).json()["data"]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        pytest.skip(f"LM Studio is not reachable at {base}: {exc}")
    loaded = [m["id"] for m in models if m.get("type") == "vlm" and m.get("state") == "loaded"]
    if not loaded:
        pytest.skip("no vision model (type vlm) is loaded in LM Studio; load one, for example "
                    f"`lms load {LMSTUDIO_MODEL} -c 65536`")
    return f"lmstudio:{loaded[0]}"


@pytest.fixture
def unreachable_hub_error():
    """Run a tool in a fresh Python whose Hugging Face endpoint is port 9 (discard) on this computer,
    which refuses the connection, and return what it raised (``module.Type message``). A fresh
    process: the Hub library reads HF_ENDPOINT when it is imported and caches provider lookups for the
    life of the process."""
    import json
    import sys

    script = ("import asyncio, json, pathlib, sys\n"
              "from orchestrator.tools import BUILTIN_TOOLS, ToolContext\n"
              "try:\n"
              "    asyncio.run(BUILTIN_TOOLS[sys.argv[1]].fn(ToolContext(pathlib.Path(sys.argv[3])), "
              "**json.loads(sys.argv[2])))\n"
              "    print('NO ERROR')\n"
              "except Exception as exc:\n"
              "    print(type(exc).__module__ + '.' + type(exc).__name__, exc)\n")

    def run(tool: str, args: dict, workspace: Path) -> str:
        env = {**os.environ, "HF_ENDPOINT": "http://127.0.0.1:9", "HF_TOKEN": "hf_dummy_token_for_the_test"}
        done = subprocess.run([sys.executable, "-c", script, tool, json.dumps(args), str(workspace)],
                              env=env, capture_output=True, text=True, timeout=120)
        print(done.stdout, done.stderr[-500:])
        return done.stdout

    return run
