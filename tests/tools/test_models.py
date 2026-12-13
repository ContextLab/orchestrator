"""Model tools, run for real: ask_model (live, Anthropic) and the embedding index (a real
sentence-transformers model, marked network)."""

import asyncio
import re

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError, models

NEW_TOOLS = ["ask_model", "embed_index", "embed_search"]
SERVICE_DOWN = re.compile(r"rate limit|HTTP 5\d\d|\b429\b", re.IGNORECASE)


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


def test_registered_and_none_is_code():
    for name in NEW_TOOLS:
        assert name in BUILTIN_TOOLS, name
    assert not CODE_TOOLS & set(NEW_TOOLS)
    assert models.CODE == set()


# ------------------------------------------------------------------ pure pieces
def test_chunks_pack_paragraphs_and_split_long_ones():
    text = "para one.\n\npara two.\n\n" + "w " * 1500
    chunks = models._chunks(text)
    assert chunks[0].startswith("para one.\n\npara two.")
    assert all(0 < len(c) <= models.CHUNK_CHARS for c in chunks)
    assert len(chunks) >= 3
    assert " ".join(" ".join(chunks).split()) == " ".join(text.split())  # nothing lost


def test_chunks_of_blank_text_is_empty():
    assert models._chunks("  \n\n ") == []


# ------------------------------------------------------------------ argument checks (no network)
@pytest.mark.parametrize("tool, args, message", [
    ("ask_model", {"prompt": "hi"}, "model"),  # no default model outside an agent step
    ("ask_model", {"prompt": "hi", "model": "noprovider"}, "provider:model"),
    ("ask_model", {"prompt": "hi", "model": "nosuch:m"}, "unknown provider"),
    ("embed_index", {"paths": ["a.txt"], "index": "../x"}, "index"),
    ("embed_index", {"paths": [], "index": "i"}, "paths"),
    ("embed_index", {"paths": ["missing.txt"]}, "missing.txt"),
    ("embed_index", {"paths": ["../x.txt"]}, "outside the workspace"),
    ("embed_index", {"paths": ["a.txt"], "model": "../m"}, "org/name"),
    ("embed_search", {"query": "q", "index": "../x"}, "index"),
    ("embed_search", {"query": "q", "index": "nothere"}, "embed_index"),
    ("embed_search", {"query": "q", "k": 0}, "k"),
])
def test_bad_arguments_are_refused_with_the_fix(ctx, tool, args, message):
    ctx.path("a.txt").write_text("hello")
    with pytest.raises(ToolError, match=message):
        asyncio.run(BUILTIN_TOOLS[tool].fn(ctx, **args))


# ------------------------------------------------------------------ ask_model
@pytest.mark.live
def test_ask_model_anthropic_answers_two_plus_two(tmp_path, anthropic_model):
    out = call(ToolContext(tmp_path), "ask_model", prompt="What is 2+2? Answer with just the number.",
               model=anthropic_model)
    assert "4" in out["text"]
    assert out["model"] == anthropic_model


@pytest.mark.live
def test_ask_model_defaults_to_the_steps_own_model_and_takes_a_system_prompt(tmp_path, anthropic_model):
    out = call(ToolContext(tmp_path, model=anthropic_model), "ask_model",
               prompt="What is 2+2?", system="Answer only with the number, spelled as a word in French.")
    assert out["model"] == anthropic_model
    assert "quatre" in out["text"].lower()


@pytest.mark.live
def test_ask_model_in_a_tool_step_uses_the_pipelines_default_model(tmp_path, lmstudio_model, write_pipeline):
    """A tool step (no agent) calling ask_model without a model asks the pipeline's models: default."""
    from orchestrator import run

    pipeline = write_pipeline(f"""
        name: ask-default
        models:
          default: {lmstudio_model}
        steps:
          - id: ask
            tool: ask_model
            args: {{prompt: "What is 2+2? Answer with just the number."}}
        outputs:
          answer: $ask
    """)
    result = run(pipeline, runs_dir=tmp_path / "runs", echo=None)
    print(result.outputs)
    assert result.outputs["answer"]["model"] == lmstudio_model and "4" in result.outputs["answer"]["text"]


def test_ask_model_in_a_tool_step_without_a_default_model_says_how_to_give_one(tmp_path, write_pipeline):
    from orchestrator import RunFailed, run

    pipeline = write_pipeline("""
        name: ask-no-default
        steps:
          - id: ask
            tool: ask_model
            args: {prompt: "hi"}
    """)
    with pytest.raises(RunFailed) as e:
        run(pipeline, runs_dir=tmp_path / "runs", echo=None)
    print(e.value)
    assert "no model to ask: pass model as provider:model" in str(e.value)
    assert "models: default" in str(e.value)


@pytest.mark.live
def test_ask_model_tokens_count_in_the_run_totals_and_the_record(tmp_path, anthropic_model, write_pipeline):
    """A tool step calling ask_model: its tokens reach RunResult.usage, events.jsonl has the
    model_call, and the report's token count includes them."""
    import json

    from orchestrator import run

    pipeline = write_pipeline(f"""
        name: ask-usage
        steps:
          - id: ask
            tool: ask_model
            args: {{prompt: "What is 2+2? Answer with just the number.", model: "{anthropic_model}"}}
        outputs:
          answer: $ask.text
        """)
    result = run(pipeline, runs_dir=tmp_path / "runs", echo=None)
    print(result.outputs, result.usage)
    assert "4" in result.outputs["answer"]
    used = result.usage[anthropic_model]
    assert used["input_tokens"] > 0 and used["output_tokens"] > 0
    events = [json.loads(line) for line in (result.run_dir / "events.jsonl").read_text().splitlines()]
    calls = [e for e in events if e["event"] == "model_call"]
    assert len(calls) == 1 and calls[0]["tool"] == "ask_model" and calls[0]["path"] == "ask"
    assert calls[0]["input_tokens"] == used["input_tokens"]
    total = used["input_tokens"] + used["output_tokens"]
    assert f"{total:,}" in result.report.read_text()


# ------------------------------------------------------------------ embeddings
NO_MODULES_JSON = "hf-internal-testing/tiny-random-bert"  # safetensors, but no modules.json


@pytest.fixture
def docs(ctx):
    ctx.path("notes").mkdir()
    ctx.path("notes/cats.txt").write_text(
        "Cats are small carnivorous mammals. A cat purrs when content, chases mice, and sleeps "
        "most of the day. Kittens are young cats.")
    ctx.path("notes/rockets.txt").write_text(
        "A rocket engine burns propellant to produce thrust. Orbital launch vehicles use multiple "
        "stages to reach space.")
    ctx.path("notes/bread.txt").write_text(
        "Sourdough bread is made from flour, water and salt, risen with a wild yeast starter.")
    return ["notes/cats.txt", "notes/rockets.txt", "notes/bread.txt"]


@pytest.mark.network
def test_embed_index_then_search_ranks_the_cat_file_first(ctx, docs):
    built = call(ctx, "embed_index", paths=docs)
    assert built["index"] == "default" and built["chunks"] == 3
    assert ctx.path(".scratch/run/embeddings/default").is_dir()
    hits = call(ctx, "embed_search", query="my kitten purrs and chases mice", k=3)["hits"]
    assert [h["path"] for h in hits][0] == "notes/cats.txt"
    assert len(hits) == 3
    assert hits[0]["score"] > hits[1]["score"] >= hits[2]["score"]
    assert "purrs" in hits[0]["chunk"]


@pytest.mark.network
def test_embed_index_takes_a_folder_and_named_indexes_are_separate(ctx, docs):
    built = call(ctx, "embed_index", paths=["notes"], index="folder")
    assert built["chunks"] == 3
    call(ctx, "embed_index", paths=["notes/bread.txt"], index="bread")
    hits = call(ctx, "embed_search", query="how to bake with a starter", index="bread", k=5)["hits"]
    assert [h["path"] for h in hits] == ["notes/bread.txt"]  # k is an upper bound: one chunk indexed


@pytest.mark.network
def test_embed_index_refuses_a_model_without_safetensors(ctx, docs):
    with pytest.raises(ToolError, match="safetensors"):
        call(ctx, "embed_index", paths=docs, model="sshleifer/tiny-gpt2")


@pytest.mark.network
def test_embed_index_takes_a_model_without_modules_json(ctx, docs):
    built = call(ctx, "embed_index", paths=docs, index="plain", model=NO_MODULES_JSON)
    assert built["chunks"] == 3
    hits = call(ctx, "embed_search", query="cats", index="plain", k=2)["hits"]
    assert len(hits) == 2


@pytest.mark.network
def test_embed_index_unknown_model_is_a_tool_error(ctx, docs):
    with pytest.raises(ToolError, match="no such model"):
        call(ctx, "embed_index", paths=docs, model="orchestrator-tests/does-not-exist-9f3a")


def test_embed_search_with_a_damaged_index_is_a_tool_error(ctx):
    d = ctx.path(".scratch/run/embeddings/broken")
    d.mkdir(parents=True)
    (d / "chunks.json").write_text("{not json")
    with pytest.raises(ToolError, match="damaged.*embed_index"):
        asyncio.run(BUILTIN_TOOLS["embed_search"].fn(ctx, query="q", index="broken"))
    (d / "chunks.json").write_text('{"model": "x/y"}')  # no "chunks"
    with pytest.raises(ToolError, match="damaged.*embed_index"):
        asyncio.run(BUILTIN_TOOLS["embed_search"].fn(ctx, query="q", index="broken"))


def test_embed_index_does_not_follow_a_symlink_out_of_the_workspace(ctx, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "secret.txt"
    outside.write_text("the outside secret")
    ctx.path("notes").mkdir()
    ctx.path("notes/ok.txt").write_text("fine")
    (ctx.workspace / "notes" / "link.txt").symlink_to(outside)
    chunks, skipped = models._file_chunks(ctx, ["notes"])
    assert chunks == [{"path": "notes/ok.txt", "chunk": "fine"}] and skipped == 0
    with pytest.raises(ToolError, match="outside the workspace"):
        models._file_chunks(ctx, ["notes/link.txt"])


@pytest.fixture
def left_out(ctx):
    """notes/ with one text file, and one each unreadable, binary, over 5 MB and hidden, a subfolder
    that cannot be listed (with a text file in it) and a hidden subfolder that cannot be listed; the
    locked ones are opened again afterwards, so the temporary folder can be removed."""
    import os

    ctx.path("notes/.private").mkdir(parents=True)
    ctx.path("notes/ok.txt").write_text("A readable note about cats.")
    ctx.path("notes/binary.dat").write_bytes(b"\xff\xfe\x00\x81 not utf-8")
    ctx.path("notes/big.txt").write_text("x" * (models.MAX_FILE_BYTES + 1))
    ctx.path("notes/.hidden.txt").write_text("hidden")
    ctx.path("notes/.private/p.txt").write_text("private")
    ctx.path("notes/lockeddir").mkdir()
    ctx.path("notes/lockeddir/inside.txt").write_text("cannot be listed")
    locked = [ctx.path("notes/locked.txt"), ctx.path("notes/lockeddir"), ctx.path("notes/.private")]
    locked[0].write_text("cannot be read")
    for p in locked:
        os.chmod(p, 0)
    yield ctx
    for p in locked:
        os.chmod(p, 0o755)


def test_unreadable_files_and_folders_in_a_folder_are_skipped_and_counted(left_out):
    """One unreadable file or folder must not stop a folder's index: each is left out like binary and
    over-5 MB files, and counted with them in ``skipped`` (a folder that cannot be listed counts once;
    hidden files and folders are left out without being counted). An unreadable file or folder named
    in paths is an error that says it cannot be read; a hidden file named there is indexed."""
    chunks, skipped = models._file_chunks(left_out, ["notes"])
    print(chunks, skipped)
    assert chunks == [{"path": "notes/ok.txt", "chunk": "A readable note about cats."}]
    assert skipped == 4
    with pytest.raises(ToolError, match=r"^notes/locked.txt cannot be read \(.*\): check its"):
        models._file_chunks(left_out, ["notes/locked.txt"])
    for folder in ("notes/lockeddir", "notes/.private"):
        with pytest.raises(ToolError, match=rf"^{folder} cannot be read \(.*\): check its permissions"):
            models._file_chunks(left_out, [folder])
    assert models._file_chunks(left_out, ["notes/.hidden.txt"]) == (
        [{"path": "notes/.hidden.txt", "chunk": "hidden"}], 0)
    left_out.path("notes/.open").mkdir()
    left_out.path("notes/.open/o.txt").write_text("open")
    assert models._file_chunks(left_out, ["notes/.open"]) == (
        [{"path": "notes/.open/o.txt", "chunk": "open"}], 0)


def test_embed_index_refuses_a_named_folder_it_cannot_read(left_out):
    """Refused before any model is loaded, with the reason, not as a folder that holds no text."""
    with pytest.raises(ToolError) as e:
        call(left_out, "embed_index", paths=["notes/lockeddir"])
    print(e.value)
    assert str(e.value).startswith("notes/lockeddir cannot be read (")
    assert "hold no text" not in str(e.value)


@pytest.mark.network
def test_embed_index_reports_the_files_it_skipped(left_out):
    built = call(left_out, "embed_index", paths=["notes"])
    print(built)
    assert built == {"chunks": 1, "index": "default", "skipped": 4}


def _looped(ctx):
    """notes/ with two text files around a link that leads to itself (notes/m -> notes/m)."""
    ctx.path("notes").mkdir()
    ctx.path("notes/a.txt").write_text("A note about cats.")
    ctx.path("notes/z.txt").write_text("A note about bread.")
    (ctx.workspace / "notes" / "m").symlink_to(ctx.workspace / "notes" / "m")


def test_a_looping_link_does_not_hide_its_folder(ctx):
    _looped(ctx)
    chunks, skipped = models._file_chunks(ctx, ["notes"])
    print(chunks, skipped)
    assert [c["path"] for c in chunks] == ["notes/a.txt", "notes/z.txt"] and skipped == 0


@pytest.mark.network
def test_embed_index_indexes_a_folder_with_a_looping_link(ctx):
    _looped(ctx)
    built = call(ctx, "embed_index", paths=["notes"])
    print(built)
    assert built == {"chunks": 2, "index": "default", "skipped": 0}


def test_embed_index_stops_reading_once_over_the_chunk_cap(ctx):
    """4000 files of 4 chunks each: the cap (10 000) is passed after about 2500 files, and the call fails
    there, before any model is loaded, without reading the rest. The last file (in the walk's name
    order) cannot be read at all: named on its own it is an error. The cap's error says how many files
    were read, which must be the 2501 that pass the cap, not all 4001."""
    import os
    import time

    from orchestrator.tools.models import _file_chunks

    folder = ctx.workspace / "many"
    folder.mkdir()
    paragraph = "word " * 180  # 900 characters: one chunk each
    for i in range(4000):
        (folder / f"f{i:04d}.txt").write_text("\n\n".join([paragraph.strip()] * 4))
    sentinel = folder / "zzzz.txt"
    sentinel.write_text("never read")
    os.chmod(sentinel, 0)
    try:
        # what reading past the cap would run into
        with pytest.raises(ToolError, match=r"^many/zzzz.txt cannot be read \(.*\): ") as e:
            _file_chunks(ctx, ["many/zzzz.txt"])
        print(e.value)
        began = time.monotonic()
        with pytest.raises(ToolError, match=r"over 10000 chunks, the limit \(reached after reading "
                                            r"(\d+) files\): index fewer or smaller files") as cap:
            call(ctx, "embed_index", paths=["many"])
        took = time.monotonic() - began
    finally:
        os.chmod(sentinel, 0o644)
    read = int(re.search(r"after reading (\d+) files", str(cap.value))[1])
    print(f"{took:.2f} s; {read} of 4001 files read")
    assert read == 2501 and took < 10  # 2501 files make 10 004 chunks
