"""Hugging Face tools: download a repo or file, run a model with a transformers pipeline, and use a
Hub bucket.

Loading a model can run code (``trust_remote_code``, and pickle-based weights read with
``torch.load``). ``hf_run_model`` therefore never trusts remote code and loads only ``.safetensors``
weights (a data format) of a revision it has pinned. Even so ``hf_run_model`` is a code tool: a pipeline
runs a model on caller-chosen inputs (media pipelines read files and fetch URLs) and options. So is
``hf_bucket``, which can write the workspace to the user's Hugging Face account."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, TypedDict

from .._lazy import lazy_import
from .core import MAX_OUTPUT_CHARS, ToolContext, ToolError, _truncate, tool_from_function
from .research import DATASET_TIME_FACTOR, HUB_ID, _fit, _hub_error, _tree_bytes

CODE = {"hf_bucket", "hf_run_model"}  # see the module docstring

DOWNLOAD_MB = 500  # hf_download refuses a download over this many megabytes
MODEL_MB = 2000  # hf_run_model and embed_index refuse a model whose weights are over this
BUCKET_MB = 500  # hf_bucket download and upload refuse a file over this
CHUNK_BYTES = 64 * 1024
KINDS = ("model", "dataset", "space")
_TASK = re.compile(r"[a-z0-9][a-z0-9\-]*")
ALLOWED_OPTIONS = frozenset({  # pipeline call options: sampling and output shape, never how or what to load
    "top_k", "top_p", "temperature", "do_sample", "num_beams", "max_new_tokens", "min_new_tokens",
    "max_length", "num_return_sequences", "truncation", "padding", "batch_size", "return_all_scores",
    "function_to_apply", "return_full_text"})


_BARE_ID = re.compile(r"[A-Za-z0-9_][\w.\-]*")  # the Hub's older ids without an organization


def hub_id(value: str, what: str = "repo_id", *, bare: bool = False) -> str:
    """``value`` if it is a Hub ``org/name`` id (or, with ``bare``, a name without an organization,
    as older models have); else a ToolError."""
    if not (HUB_ID.fullmatch(value) or (bare and _BARE_ID.fullmatch(value))):
        raise ToolError(f"{what} '{value}' is not a Hub id: use org/name such as sshleifer/tiny-gpt2")
    return value


def _hub_token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


def pinned_safetensors_model(hub: Any, model: str, what: str, cap_mb: float = MODEL_MB,
                             revision: str | None = None) -> str:
    """The commit hash of the Hub model ``model`` (the revision to load, so it cannot change between
    this check and the load), after checking it has ``.safetensors`` weights within ``cap_mb`` and is
    not a folder here. Pickle-based weights (``.bin``, ``.pt``) can run code when loaded, so a model
    without safetensors is refused. With ``revision`` (a commit hash) that commit is checked and
    returned instead of the current one."""
    hub_id(model, "model", bare=True)
    if Path(model).exists():
        raise ToolError(f"'{model}' is also a folder in the working directory, which the loader would "
                        "use instead of the Hub model: run from another directory or pick another model")
    try:
        info = hub.HfApi().model_info(model, revision=revision, files_metadata=True, token=_hub_token())
    except Exception as exc:  # the Hub library raises its own and httpx's exception types
        raise _hub_error(exc, what, "model") from exc
    weights = [s for s in info.siblings or [] if s.rfilename.endswith(".safetensors")]
    if not weights:
        raise ToolError(f"{what} failed: {model} has no .safetensors weights, and weights stored as "
                        "pickle (.bin, .pt) can run code when loaded: pick a model that has "
                        "model.safetensors, or download its files with hf_download")
    total = sum(s.size or 0 for s in weights)
    if total > cap_mb * 1024 * 1024:
        raise ToolError(f"{what} failed: the weights of {model} are {total / 1024 / 1024:.0f} MB, over the "
                        f"{cap_mb:g} MB limit: pick a smaller model")
    return str(info.sha)


# ------------------------------------------------------------------ hf_download
class HfDownloadResult(TypedDict):
    path: str
    files: list[str]


async def hf_download(repo_id: str, kind: str = "model", filename: str | None = None,
                      path: str | None = None, *, context: ToolContext) -> HfDownloadResult:
    """Download a Hugging Face Hub repo, or one file of it, into the workspace: ``{path, files}``
    where ``files`` are the downloaded files relative to the workspace. ``repo_id`` is the Hub's
    ``org/name``; ``kind`` is ``model`` (default), ``dataset`` or ``space``; ``filename`` is one file
    of the repo (default: all of them); ``path`` is the workspace folder to put them in (default
    ``hf/<org>__<name>``). The files are downloaded at the repo's current commit, which is looked up
    first. A repo or file over 500 MB is refused before anything is downloaded, the bytes on disk are
    checked during the download, and the whole job is limited to 20 times the fetch timeout (10
    minutes by default), checked between files. Nothing downloaded is run or loaded. ``HF_TOKEN`` from
    the environment, if set, is used for private or gated repos."""
    hub_id(repo_id)
    if kind not in KINDS:
        raise ToolError(f"unknown kind '{kind}': use {', '.join(KINDS)}")
    if filename is not None and (not filename or filename.startswith("/") or "\\" in filename
                                 or ".." in filename.split("/")):
        raise ToolError(f"filename '{filename}' must be a path inside the repo, such as config.json: "
                        "no leading / and no ..")
    rel = path if path is not None else f"hf/{repo_id.replace('/', '__')}"
    out = context.path(rel)
    if out.exists() and not out.is_dir():
        raise ToolError(f"{rel} is a file: give a folder name for the downloaded files")
    hub = lazy_import("huggingface_hub", "hf", "downloading from Hugging Face")
    cap = int(DOWNLOAD_MB * 1024 * 1024)
    limit = context.fetch_timeout * DATASET_TIME_FACTOR
    deadline = time.monotonic() + limit
    what = f"download of {repo_id}"

    def download() -> list[str]:
        info = hub.HfApi().repo_info(repo_id, repo_type=kind, files_metadata=True, token=_hub_token())
        siblings = {s.rfilename: s.size or 0 for s in info.siblings or []}
        if filename is not None and filename not in siblings:
            names = sorted(siblings)
            raise ToolError(f"{what} failed: {repo_id} has no file '{filename}' "
                            f"(its files: {', '.join(names[:30])}{', ...' if len(names) > 30 else ''})")
        wanted = [filename] if filename is not None else sorted(siblings)
        total = sum(siblings[name] for name in wanted)
        if total > cap:
            raise ToolError(f"{what} failed: {total / 1024 / 1024:.1f} MB is over the {DOWNLOAD_MB:g} MB "
                            "limit: ask for one file with filename")
        out.mkdir(parents=True, exist_ok=True)
        try:
            for name in wanted:
                if time.monotonic() > deadline:
                    raise ToolError(f"{what} took longer than {limit:g} s: try again, ask for one file "
                                    "with filename or raise the step's fetch timeout")
                hub.hf_hub_download(repo_id, name, repo_type=kind, revision=info.sha, local_dir=out,
                                    token=_hub_token())
                if _tree_bytes(out) > cap:
                    raise ToolError(f"{what} failed: over the {DOWNLOAD_MB:g} MB limit on disk: ask for "
                                    "one file with filename")
        finally:
            shutil.rmtree(out / ".cache", ignore_errors=True)
        return [f"{rel.rstrip('/')}/{name}" for name in wanted]

    try:
        async with asyncio.timeout(limit):
            files = await asyncio.to_thread(download)
    except ToolError:
        raise
    except TimeoutError:
        raise ToolError(f"{what} took longer than {limit:g} s: try again, ask for one file with "
                        "filename or raise the step's fetch timeout") from None
    except Exception as exc:  # the Hub library raises its own and httpx's exception types
        raise _hub_error(exc, what, kind) from exc
    return {"path": rel, "files": files}


# ------------------------------------------------------------------ hf_run_model
class HfRunModelResult(TypedDict):
    outputs: Any


def _parse_inputs(text: str) -> Any:
    """``text`` as JSON when that gives a string, list or object; otherwise ``text`` itself."""
    try:
        value = json.loads(text)
    except ValueError:
        return text
    return value if isinstance(value, str | list | dict) else text


def _parse_options(text: str | None) -> dict[str, Any]:
    if text is None or not text.strip():
        return {}
    try:
        options = json.loads(text)
    except ValueError as exc:
        raise ToolError(f"options is not valid JSON ({exc}): pass a JSON object such as "
                        '{"top_k": 3}') from None
    if not isinstance(options, dict):
        raise ToolError('options must be a JSON object such as {"top_k": 3}: got '
                        f"{type(options).__name__}")
    for key, value in options.items():
        if key not in ALLOWED_OPTIONS:
            raise ToolError(f"option '{key}' is not allowed (it could load or run other code): use "
                            f"only {', '.join(sorted(ALLOWED_OPTIONS))}")
        if value is not None and not isinstance(value, str | int | float | bool):
            raise ToolError(f"option '{key}' must be a string, number or boolean: no lists or objects")
    return options


def _plain(value: Any) -> Any:
    """``value`` as JSON-like data: tensors and numpy values become lists and numbers."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else str(value)
    if hasattr(value, "tolist"):  # numpy arrays and scalars, torch tensors
        return _plain(value.tolist())
    return _truncate(str(value), 2000)


async def hf_run_model(task: str, model: str, inputs: str, options: str | None = None, *,
                       context: ToolContext) -> HfRunModelResult:
    """Run a Hugging Face ``transformers`` pipeline on this computer (on the Apple GPU when there is
    one, else the CPU): ``{outputs}``, whatever the pipeline returns as JSON (``sentiment-analysis``
    gives ``[{label, score}]``). ``task`` is the pipeline task (``sentiment-analysis``,
    ``text-classification``, ``fill-mask``, ``summarization``, ``text-generation`` ...); ``model`` the
    Hub's ``org/name`` (or an older id without an organization); ``inputs`` is a JSON string, list
    or object (or plain text), such as ``"I love this"`` or
    ``["a", "b"]``; ``options`` is a JSON object of pipeline call options (``{"top_k": 3}``,
    ``{"max_new_tokens": 30}``). For safety the model is loaded at its current commit from
    ``.safetensors`` weights only and remote code is never trusted: a model that has only pickle
    weights (``.bin``) is refused, as is one with over 2000 MB of weights. The first use of a model
    downloads it into the Hugging Face cache; the whole call is limited to 20 times the fetch timeout.
    Output over 20000 characters is refused. ``HF_TOKEN`` from the environment is used for private or
    gated models."""
    hub_id(model, "model", bare=True)
    if not _TASK.fullmatch(task):
        raise ToolError(f"task '{task}' is not a pipeline task: use a name such as sentiment-analysis")
    call_options = _parse_options(options)
    data = _parse_inputs(inputs)
    hub = lazy_import("huggingface_hub", "hf", "running Hugging Face models")
    transformers = lazy_import("transformers", "hf", "running Hugging Face models")
    limit = context.fetch_timeout * DATASET_TIME_FACTOR

    def run() -> Any:
        sha = pinned_safetensors_model(hub, model, f"running {model}")
        torch = lazy_import("torch", "hf", "running Hugging Face models")

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        try:
            pipe = transformers.pipeline(task, model=model, revision=sha, use_safetensors=True,
                                         trust_remote_code=False, device=device, token=_hub_token())
        except (KeyError, ValueError, OSError) as exc:
            raise ToolError(f"loading {model} for {task} failed: {type(exc).__name__}: {exc}: check the "
                            "task fits the model (the model's page lists its task)") from exc
        try:
            return pipe(data, **call_options)
        except (TypeError, ValueError, KeyError) as exc:
            raise ToolError(f"running {model} failed: {type(exc).__name__}: {exc}: check inputs and "
                            f"options fit the {task} task") from exc

    try:
        async with asyncio.timeout(limit):
            raw = await asyncio.to_thread(run)
    except ToolError:
        raise
    except TimeoutError:
        raise ToolError(f"running {model} took longer than {limit:g} s: try a smaller model or "
                        "shorter inputs, or raise the step's fetch timeout") from None
    except Exception as exc:  # the Hub library and transformers raise their own exception types
        raise _hub_error(exc, f"running {model}", "model") from exc
    outputs = _plain(raw)
    if len(json.dumps(outputs, ensure_ascii=False)) > MAX_OUTPUT_CHARS:
        raise ToolError(f"the output of {model} is over {MAX_OUTPUT_CHARS} characters: give fewer inputs "
                        "or limit the output with options such as max_new_tokens")
    return {"outputs": outputs}


# ------------------------------------------------------------------ hf_bucket
BUCKET_ACTIONS = ("list", "read", "download", "upload")


def _bucket_remote(bucket: str, path: str, *, need_path: bool) -> str:
    """The ``hf://buckets/<bucket>/<path>`` address; ``path`` stays inside the bucket."""
    hub_id(bucket, "bucket")
    parts = path.strip("/").split("/") if path.strip("/") else []
    if path.startswith("/") or "\\" in path or any(p in ("", ".", "..") for p in parts):
        raise ToolError(f"path '{path}' must be a path inside the bucket, such as data/file.txt: "
                        "no leading /, no .., no empty parts")
    if need_path and not parts:
        raise ToolError("path is empty: give the file's path inside the bucket (list shows them)")
    return f"hf://buckets/{bucket}/" + "/".join(parts)


async def hf_bucket(action: str, bucket: str, path: str = "", local: str | None = None,
                    max_bytes: int = 1_000_000, *, context: ToolContext) -> dict[str, Any]:
    """Use a Hugging Face Hub bucket (``hf://buckets/<bucket>/<path>``). ``bucket`` is ``org/name``
    and ``path`` is inside it (no ``..``). ``action`` is ``list`` (the files under ``path``, default
    the root: ``{files: [{name, type, size}]}``), ``read`` (the file's text, at most ``max_bytes``
    bytes, default 1000000: ``{text, bytes_read, truncated}``, with ``text`` cut to 20000 characters),
    ``download`` (the file into the workspace file ``local``: ``{path, bytes_read}``) or ``upload``
    (the workspace file ``local`` to the bucket file ``path``, replacing it: ``{path, bytes_read}``).
    Files over 500 MB are refused. Uses ``HF_TOKEN`` from the environment (needed for ``upload`` and
    for private buckets). This tool can write to your Hugging Face account, so it counts as a code
    tool."""
    if action not in BUCKET_ACTIONS:
        raise ToolError(f"unknown action '{action}': use {', '.join(BUCKET_ACTIONS)}")
    remote = _bucket_remote(bucket, path, need_path=action != "list")
    if action == "read" and max_bytes < 1:
        raise ToolError("max_bytes must be at least 1: pass the most bytes to read")
    if action in ("download", "upload") and not local:
        raise ToolError(f"{action} needs local: give the workspace file to "
                        f"{'write' if action == 'download' else 'send'}")
    target = context.path(local) if local else None
    if action == "upload":
        assert target is not None
        if not target.is_file():
            raise ToolError(f"{local} is not a file in the workspace: give an existing file to upload")
        if not _hub_token():
            raise ToolError("upload needs HF_TOKEN in the environment: set it to a token that can write "
                            "to the bucket")
        if target.stat().st_size > BUCKET_MB * 1024 * 1024:
            raise ToolError(f"{local} is over the {BUCKET_MB} MB limit: upload a smaller file")
    hub = lazy_import("huggingface_hub", "hf", "using Hugging Face buckets")
    limit = context.fetch_timeout * DATASET_TIME_FACTOR
    prefix = f"buckets/{bucket}/"

    def run() -> dict[str, Any]:
        fs = hub.HfFileSystem(token=_hub_token() or False)  # never a token saved by `hf auth login`
        if action == "list":
            entries = fs.ls(remote.removesuffix("/"), detail=True)
            files = [{"name": e["name"].removeprefix("hf://").removeprefix(prefix),
                      "type": e["type"], "size": e.get("size") or 0} for e in entries]
            kept, truncated = _fit(files)
            return {"files": kept, "truncated": truncated}
        if action == "read":
            with fs.open(remote, "rb") as f:
                data = bytearray()
                while len(data) < max_bytes:
                    chunk = f.read(min(CHUNK_BYTES, max_bytes - len(data)))
                    if not chunk:
                        break
                    data += chunk
                more = len(data) == max_bytes and bool(f.read(1))
            return {"text": _truncate(data.decode("utf-8", errors="replace")), "bytes_read": len(data),
                    "truncated": more}
        assert target is not None
        if action == "download":
            if fs.info(remote).get("size", 0) > BUCKET_MB * 1024 * 1024:
                raise ToolError(f"{path} is over the {BUCKET_MB} MB limit: download a smaller file")
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            size = 0
            try:
                with fs.open(remote, "rb") as src, part.open("wb") as dst:
                    while chunk := src.read(CHUNK_BYTES):
                        size += len(chunk)
                        if size > BUCKET_MB * 1024 * 1024:
                            raise ToolError(f"{path} is over the {BUCKET_MB} MB limit: download a "
                                            "smaller file")
                        dst.write(chunk)
                part.replace(target)
            finally:
                part.unlink(missing_ok=True)
            return {"path": local, "bytes_read": size}
        with target.open("rb") as src, fs.open(remote, "wb") as dst:
            size = 0
            while chunk := src.read(CHUNK_BYTES):
                size += len(chunk)
                dst.write(chunk)
        return {"path": path, "bytes_read": size}

    try:
        async with asyncio.timeout(limit):
            return await asyncio.to_thread(run)
    except ToolError:
        raise
    except TimeoutError:
        raise ToolError(f"bucket {action} took longer than {limit:g} s: try a smaller file or raise "
                        "the step's fetch timeout") from None
    except FileNotFoundError:
        raise ToolError(f"bucket {action} failed: nothing at {remote}: use list to see what the bucket "
                        "holds, and check the bucket id") from None
    except Exception as exc:  # the Hub library raises its own and httpx's exception types
        raise _hub_error(exc, f"bucket {action}", "bucket") from exc


TOOLS = [tool_from_function(fn.__name__, fn) for fn in (hf_download, hf_run_model, hf_bucket)]


# what the tools need: optional libraries (the extras of pyproject.toml, imported with lazy_import)
# and programs that must be installed (found with system_program); tests/test_docs.py checks them
EXTRAS: dict[str, tuple[str, ...]] = {
    "hf_download": ("hf",),
    "hf_run_model": ("hf",),
    "hf_bucket": ("hf",),
}
