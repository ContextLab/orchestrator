"""Hugging Face tools, run for real: downloads, a transformers pipeline and a bucket (marked network;
the bucket test is live and needs ORCHESTRATOR_TEST_BUCKET, a bucket the token may write to)."""

import asyncio
import json
import os
import re

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError, hf

NEW_TOOLS = ["hf_download", "hf_run_model", "hf_bucket"]
SERVICE_DOWN = re.compile(r"rate limit|HTTP 5\d\d|\b429\b", re.IGNORECASE)
TINY = "sshleifer/tiny-gpt2"  # 2.5 MB, weights only as pytorch_model.bin (a pickle)
SENTIMENT = "distilbert-base-uncased-finetuned-sst-2-english"  # has model.safetensors


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(tmp_path)


def call(ctx, tool, **args):
    try:
        return asyncio.run(BUILTIN_TOOLS[tool].fn(ctx, **args))
    except ToolError as exc:
        if SERVICE_DOWN.search(str(exc)):
            pytest.skip(f"{tool}: the service is unavailable right now: {exc}")
        raise


def test_registered_and_hf_bucket_and_hf_run_model_are_code():
    for name in NEW_TOOLS:
        assert name in BUILTIN_TOOLS, name
    # hf_bucket can write the workspace to the user's account; hf_run_model runs a model's pipeline
    # on caller-chosen inputs; hf_download only reads public data
    assert CODE_TOOLS & set(NEW_TOOLS) == {"hf_bucket", "hf_run_model"}
    assert hf.CODE == {"hf_bucket", "hf_run_model"}


# ------------------------------------------------------------------ argument checks (no network)
@pytest.mark.parametrize("tool, args, message", [
    ("hf_download", {"repo_id": "../etc", "kind": "model"}, "org/name"),
    ("hf_download", {"repo_id": "gpt2"}, "org/name"),
    ("hf_download", {"repo_id": TINY, "kind": "paper"}, "kind"),
    ("hf_download", {"repo_id": TINY, "path": "../outside"}, "outside the workspace"),
    ("hf_download", {"repo_id": TINY, "filename": "../x"}, "filename"),
    ("hf_download", {"repo_id": TINY, "filename": "/etc/passwd"}, "filename"),
    ("hf_run_model", {"task": "sentiment-analysis", "model": "../model", "inputs": "hi"}, "org/name"),
    ("hf_run_model", {"task": "bad task!", "model": SENTIMENT, "inputs": "hi"}, "task"),
    ("hf_run_model", {"task": "sentiment-analysis", "model": SENTIMENT, "inputs": "hi",
                      "options": "{not json"}, "options"),
    ("hf_run_model", {"task": "sentiment-analysis", "model": SENTIMENT, "inputs": "hi",
                      "options": "[1]"}, "options"),
    ("hf_run_model", {"task": "sentiment-analysis", "model": SENTIMENT, "inputs": "hi",
                      "options": '{"trust_remote_code": true}'}, "trust_remote_code"),
    ("hf_run_model", {"task": "text-generation", "model": SENTIMENT, "inputs": "hi",
                      "options": '{"custom_generate": "evil/repo"}'}, "custom_generate"),
    ("hf_run_model", {"task": "text-generation", "model": SENTIMENT, "inputs": "hi",
                      "options": '{"generation_config": {"x": 1}}'}, "generation_config"),
    ("hf_run_model", {"task": "text-generation", "model": SENTIMENT, "inputs": "hi",
                      "options": '{"top_k": {"nested": 1}}'}, "top_k"),
    ("hf_bucket", {"action": "delete", "bucket": "a/b"}, "action"),
    ("hf_bucket", {"action": "list", "bucket": "nobucket"}, "bucket"),
    ("hf_bucket", {"action": "list", "bucket": "a/b", "path": "../other"}, "path"),
    ("hf_bucket", {"action": "read", "bucket": "a/b", "path": "/abs"}, "path"),
    ("hf_bucket", {"action": "read", "bucket": "a/b", "path": ""}, "path"),
    ("hf_bucket", {"action": "read", "bucket": "a/b", "path": "f", "max_bytes": 0}, "max_bytes"),
    ("hf_bucket", {"action": "download", "bucket": "a/b", "path": "f"}, "local"),
    ("hf_bucket", {"action": "download", "bucket": "a/b", "path": "f", "local": "../x"},
     "outside the workspace"),
    ("hf_bucket", {"action": "upload", "bucket": "a/b", "path": "f", "local": "missing.txt"}, "missing.txt"),
])
def test_bad_arguments_are_refused_with_the_fix(ctx, tool, args, message):
    with pytest.raises(ToolError, match=message):
        asyncio.run(BUILTIN_TOOLS[tool].fn(ctx, **args))


# ------------------------------------------------------------------ hf_download
@pytest.mark.network
def test_hf_download_one_file(ctx):
    out = call(ctx, "hf_download", repo_id=TINY, filename="config.json")
    assert out["files"] == [f"{out['path']}/config.json"]
    config = json.loads(ctx.path(out["files"][0]).read_text())
    assert config["model_type"] == "gpt2"
    assert not list(ctx.path(out["path"]).glob(".cache"))  # the Hub library's bookkeeping is removed


@pytest.mark.network
def test_hf_download_whole_repo_into_chosen_path(ctx):
    out = call(ctx, "hf_download", repo_id=TINY, path="models/tiny")
    assert out["path"] == "models/tiny"
    assert "models/tiny/config.json" in out["files"]
    assert "models/tiny/pytorch_model.bin" in out["files"]


@pytest.mark.network
def test_hf_download_refuses_a_file_the_repo_does_not_have(ctx):
    with pytest.raises(ToolError, match="no file 'nothere.bin'.*config.json"):
        call(ctx, "hf_download", repo_id=TINY, filename="nothere.bin")


@pytest.mark.network
def test_hf_download_refuses_over_the_size_cap_before_downloading(ctx, monkeypatch):
    monkeypatch.setattr(hf, "DOWNLOAD_MB", 1)
    with pytest.raises(ToolError, match="over the 1 MB limit"):
        call(ctx, "hf_download", repo_id=TINY)
    assert not ctx.path("hf").exists()


@pytest.mark.network
def test_hf_download_unknown_repo(ctx):
    with pytest.raises(ToolError, match="no such model"):
        call(ctx, "hf_download", repo_id="orchestrator-tests/does-not-exist-9f3a")


# ------------------------------------------------------------------ hf_run_model
@pytest.mark.network
def test_hf_run_model_sentiment_labels_love_positive(ctx):
    out = call(ctx, "hf_run_model", task="sentiment-analysis", model=SENTIMENT, inputs="I love this")
    assert out["outputs"][0]["label"] == "POSITIVE"
    assert out["outputs"][0]["score"] > 0.9


@pytest.mark.network
def test_hf_run_model_takes_json_list_inputs_and_options(ctx):
    out = call(ctx, "hf_run_model", task="sentiment-analysis", model=SENTIMENT,
               inputs='["I love this", "I hate this"]', options='{"top_k": 2}')
    labels = [[o["label"] for o in item] for item in out["outputs"]]
    assert len(labels) == 2 and labels[0][0] == "POSITIVE" and labels[1][0] == "NEGATIVE"


@pytest.mark.network
def test_hf_run_model_refuses_a_model_without_safetensors_weights(ctx):
    with pytest.raises(ToolError, match="safetensors"):
        call(ctx, "hf_run_model", task="text-generation", model=TINY, inputs="hello")


# ------------------------------------------------------------------ hf_bucket
@pytest.mark.network
@pytest.mark.live
def test_hf_bucket_upload_list_read_download_roundtrip(ctx):
    bucket = os.environ.get("ORCHESTRATOR_TEST_BUCKET")
    if not bucket:
        pytest.skip("ORCHESTRATOR_TEST_BUCKET is not set (a bucket the HF_TOKEN may write to)")
    if not os.environ.get("HF_TOKEN"):
        pytest.skip("HF_TOKEN is not set")
    name = f"orchestrator-test/{os.getpid()}.txt"
    text = "bucket roundtrip " + "x" * 3000
    ctx.path("up.txt").write_text(text)
    up = call(ctx, "hf_bucket", action="upload", bucket=bucket, path=name, local="up.txt")
    assert up["bytes_read"] == len(text)
    listing = call(ctx, "hf_bucket", action="list", bucket=bucket, path="orchestrator-test")
    assert any(f["name"] == name for f in listing["files"])
    got = call(ctx, "hf_bucket", action="read", bucket=bucket, path=name)
    assert got["text"] == text and got["bytes_read"] == len(text)
    short = call(ctx, "hf_bucket", action="read", bucket=bucket, path=name, max_bytes=100)
    assert short["bytes_read"] == 100 and short["text"] == text[:100]
    down = call(ctx, "hf_bucket", action="download", bucket=bucket, path=name, local="down/copy.txt")
    assert down["path"] == "down/copy.txt" and ctx.path("down/copy.txt").read_text() == text


@pytest.mark.network
def test_hf_bucket_unknown_bucket_says_what_to_do(ctx):
    with pytest.raises(ToolError, match="refused access.*HF_TOKEN|no such bucket"):
        call(ctx, "hf_bucket", action="list", bucket="orchestrator-tests/does-not-exist-9f3a")


def test_hf_bucket_upload_without_a_token_is_refused(ctx, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    ctx.path("up.txt").write_text("x")
    with pytest.raises(ToolError, match="HF_TOKEN"):
        asyncio.run(BUILTIN_TOOLS["hf_bucket"].fn(ctx, action="upload", bucket="a/b", path="f",
                                                  local="up.txt"))
