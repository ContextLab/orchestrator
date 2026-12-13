"""Model tools: ask another model a question, and index and search files by meaning.

``ask_model`` uses the pipeline's own provider configuration (the same code the agent steps use), so
it needs no new credentials. The embedding model is loaded like ``hf_run_model``'s: at a pinned
revision, from ``.safetensors`` weights only, with no remote code, so nothing here runs code."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, TypedDict

from .._lazy import lazy_import
from .core import ToolContext, ToolError, _truncate, ask_once, tool_from_function
from .files import _walk_files
from .hf import hub_id, pinned_safetensors_model
from .research import DATASET_TIME_FACTOR, _fit, _hub_error

CODE: set[str] = set()  # no code runs: see the module docstring

EMBEDDINGS_DIR = ".scratch/run/embeddings"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_CHARS = 1000  # about 200 words: long enough to carry a topic, short enough to find it
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_CHUNKS = 10_000
_INDEX_NAME = re.compile(r"[A-Za-z0-9][\w\-]{0,63}")


# ------------------------------------------------------------------ ask_model
class AskModelResult(TypedDict):
    text: str
    model: str


async def ask_model(prompt: str, model: str | None = None, system: str | None = None, *,
                    context: ToolContext) -> AskModelResult:
    """Ask a language model one question and get its reply: ``{text, model}``. ``model`` is written
    ``provider:model`` (``anthropic:claude-haiku-5-5``, ``lmstudio:qwen3``) and uses the providers
    configured for the pipeline; the default is the model of the agent step calling this tool, and in
    a tool step the pipeline's default model (``models: default``). The model sees only ``prompt``
    and the optional ``system`` text (not the step's conversation) and has no tools. ``text`` is cut
    to 20000 characters. Each call may cost money on a paid provider; its tokens count in the run's
    totals."""
    model = model or context.model or context.default_model
    if not model:
        raise ToolError("no model to ask: pass model as provider:model, such as anthropic:claude-haiku-5-5, "
                        "or declare the pipeline's default model under models: default")
    text = await ask_once(context, model, prompt, system=system or "", tool="ask_model")
    return {"text": _truncate(text), "model": model}


# ------------------------------------------------------------------ embeddings
def _chunks(text: str) -> list[str]:
    """``text`` as pieces of at most ``CHUNK_CHARS`` characters: whole paragraphs packed together, and
    a paragraph longer than that split between words."""
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if len(paragraph) <= CHUNK_CHARS:
            pieces.append(paragraph)
            continue
        current = ""
        for word in paragraph.split():
            if current and len(current) + 1 + len(word) > CHUNK_CHARS:
                pieces.append(current)
                current = ""
            current = f"{current} {word}" if current else word[:CHUNK_CHARS]
        pieces.append(current)
    chunks: list[str] = []
    for piece in filter(None, pieces):
        if chunks and len(chunks[-1]) + 2 + len(piece) <= CHUNK_CHARS:
            chunks[-1] += "\n\n" + piece
        else:
            chunks.append(piece)
    return chunks


def _index_dir(context: ToolContext, index: str) -> Path:
    if not _INDEX_NAME.fullmatch(index):
        raise ToolError(f"index '{index}' is not a name: use letters, digits, - and _ (up to 64 "
                        "characters)")
    return context.path(f"{EMBEDDINGS_DIR}/{index}")


def _file_chunks(context: ToolContext, paths: list[str]) -> tuple[list[dict[str, str]], int]:
    """``{path, chunk}`` for each chunk of each file in ``paths``, and the number of files skipped; a
    folder gives its text files (binary, over-5 MB and unreadable files in it are skipped and counted,
    and so is each folder in it that cannot be listed; hidden ones are skipped without being counted).
    Stops with a ToolError as soon as there are more than
    ``MAX_CHUNKS``, so a huge folder is never read whole."""
    if not paths:
        raise ToolError("paths is empty: list the files or folders to index")
    found: list[dict[str, str]] = []
    skipped = read = 0
    for given in paths:
        path = context.path(given)
        if not path.exists():
            raise ToolError(f"{given} does not exist: list files first (list_dir) and pass existing paths")
        explicit = path.is_file()
        unlisted: list[tuple[Path, OSError]] = []
        for file, rel in _walk_files(context, path, unlisted):  # skips links that leave the workspace
            if not explicit and any(part.startswith(".") for part in file.relative_to(path).parts):
                continue
            if file.stat().st_size > MAX_FILE_BYTES:
                if explicit:
                    raise ToolError(f"{given} is over {MAX_FILE_BYTES // 1024 // 1024} MB: split it into "
                                    "smaller files first")
                skipped += 1
                continue
            try:
                text = file.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                if explicit:
                    raise ToolError(f"{given} is not UTF-8 text: convert it to text first "
                                    "(read_pdf, read_docx ...)") from None
                skipped += 1
                continue
            except OSError as exc:
                if explicit:
                    raise ToolError(f"{rel} cannot be read ({exc.strerror}): check its permissions, or "
                                    "leave it out of paths") from None
                skipped += 1
                continue
            read += 1
            found += [{"path": rel, "chunk": chunk} for chunk in _chunks(text)]
            if len(found) > MAX_CHUNKS:
                raise ToolError(f"{', '.join(paths)} make over {MAX_CHUNKS} chunks, the limit (reached "
                                f"after reading {read} files): index fewer or smaller files")
        for folder, exc in unlisted:
            if folder == path:
                raise ToolError(f"{given} cannot be read ({exc.strerror}): check its permissions, or leave "
                                "it out of paths")
            if not any(part.startswith(".") for part in folder.relative_to(path).parts):
                skipped += 1
    return found, skipped


def _load_encoder(model: str, what: str) -> Any:
    """A sentence-transformers model at its pinned revision, loaded from safetensors weights with no
    remote code, and only from the ``sentence_transformers`` package's own module classes."""
    hub = lazy_import("huggingface_hub", "hf", what)
    st = lazy_import("sentence_transformers", "embeddings", what)
    sha = pinned_safetensors_model(hub, model, what)
    try:
        modules = json.loads(Path(hub.hf_hub_download(model, "modules.json", revision=sha)).read_text())
    except Exception as exc:  # the Hub library raises its own and httpx's exception types
        if "EntryNotFoundError" not in {c.__name__ for c in type(exc).__mro__}:
            raise _hub_error(exc, what, "model") from exc
        modules = []  # a plain transformer model: sentence-transformers builds the default modules
    foreign = [m.get("type") for m in modules
               if not str(m.get("type", "")).startswith("sentence_transformers.")]
    if foreign:
        raise ToolError(f"{what} failed: {model} uses module classes outside sentence_transformers "
                        f"({foreign}), which would run code: pick another model")
    torch = lazy_import("torch", "embeddings", what)

    try:
        return st.SentenceTransformer(model, revision=sha, trust_remote_code=False,
                                      device="mps" if torch.backends.mps.is_available() else "cpu",
                                      model_kwargs={"use_safetensors": True})
    except Exception as exc:  # transformers, sentence-transformers and torch raise their own types
        raise ToolError(f"{what} failed: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
                        ": check the model is a sentence-transformers model") from exc


class EmbedIndexResult(TypedDict):
    chunks: int
    index: str
    skipped: int


async def embed_index(paths: list[str], index: str = "default",
                      model: str = DEFAULT_EMBEDDING_MODEL, *, context: ToolContext) -> EmbedIndexResult:
    """Index text files by meaning, so ``embed_search`` can find passages by what they say: ``{chunks, index,
    skipped}``. ``paths`` are workspace files or folders (a folder gives its text files; binary, over-5 MB and
    unreadable files in it, and folders in it that cannot be listed, are skipped and counted in ``skipped``,
    and hidden files and folders are skipped without being counted; a binary, over-5 MB or unreadable file
    named in ``paths``, or a folder there that cannot be listed, is an error, and a hidden file or folder
    named there is indexed); each file is cut into chunks of up
    to 1000 characters (whole paragraphs where they fit). ``index`` names the index (letters, digits, ``-``,
    ``_``); indexing under an existing name replaces it. The index is stored in the workspace under
    ``.scratch/run/embeddings/<index>``. ``model`` is a Hub ``org/name`` sentence-transformers model (default
    ``sentence-transformers/all-MiniLM-L6-v2``, about 90 MB on first use); like ``hf_run_model`` it is loaded
    at its current commit from ``.safetensors`` weights only, with no remote code. At most 10000 chunks. Needs
    the ``embeddings`` extra."""
    hub_id(model, "model", bare=True)
    directory = _index_dir(context, index)
    chunks, skipped = await asyncio.to_thread(_file_chunks, context, paths)  # reads files: off the event loop
    if not chunks:
        raise ToolError(f"nothing to index: {', '.join(paths)} hold no text")
    limit = context.fetch_timeout * DATASET_TIME_FACTOR
    np = lazy_import("numpy", "embeddings", "building an embedding index")

    def build() -> Any:
        encoder = _load_encoder(model, f"indexing with {model}")
        return encoder.encode([c["chunk"] for c in chunks], batch_size=32, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)

    try:
        async with asyncio.timeout(limit):
            vectors = await asyncio.to_thread(build)
    except ToolError:
        raise
    except TimeoutError:
        raise ToolError(f"indexing took longer than {limit:g} s (the fixed limit for one call): index "
                        "fewer or smaller files") from None
    except Exception as exc:  # torch, MPS and the Hub library raise their own types
        raise ToolError(f"indexing with {model} failed: {type(exc).__name__}: {exc}: try a smaller "
                        "model or fewer files") from exc
    staging = directory.with_name(f".{index}-{uuid.uuid4().hex}")
    staging.mkdir(parents=True)
    try:
        np.save(staging / "vectors.npy", np.asarray(vectors, dtype="float32"))
        (staging / "chunks.json").write_text(json.dumps({"model": model, "chunks": chunks}))
        shutil.rmtree(directory, ignore_errors=True)
        staging.rename(directory)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {"chunks": len(chunks), "index": index, "skipped": skipped}


class EmbedHit(TypedDict):
    path: str
    chunk: str
    score: float


class EmbedSearchResult(TypedDict):
    hits: list[EmbedHit]


async def embed_search(query: str, index: str = "default", k: int = 5, *,
                       context: ToolContext) -> EmbedSearchResult:
    """Find the passages of an ``embed_index`` index closest in meaning to ``query``: ``{hits: [{path,
    chunk, score}]}``, best first, up to ``k`` (1 to 50, default 5). ``score`` is the cosine
    similarity (1 is identical, 0 unrelated). ``path`` is the workspace file and ``chunk`` the
    passage. The query is embedded with the model the index was built with."""
    if not 1 <= k <= 50:
        raise ToolError("k must be between 1 and 50: ask for fewer hits")
    directory = _index_dir(context, index)
    if not (directory / "chunks.json").is_file():
        raise ToolError(f"no index '{index}': build it first with embed_index")
    np = lazy_import("numpy", "embeddings", "searching an embedding index")
    try:
        stored = json.loads((directory / "chunks.json").read_text())
        chunks = stored["chunks"]
        stored["model"], chunks[0]["path"], chunks[0]["chunk"]  # noqa: B018 (the shape is checked)
        vectors = np.load(directory / "vectors.npy", allow_pickle=False)
        damaged = "" if len(vectors) == len(chunks) else f"{len(vectors)} vectors for {len(chunks)} chunks"
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        damaged = f"{type(exc).__name__}: {exc}"
    if damaged:
        raise ToolError(f"index '{index}' is damaged ({damaged}): rebuild it with embed_index")
    limit = context.fetch_timeout * DATASET_TIME_FACTOR

    def search() -> Any:
        model = hub_id(stored["model"], "model", bare=True)
        encoder = _load_encoder(model, f"searching with {model}")
        query_vector = encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True,
                                      show_progress_bar=False)[0]
        return vectors @ query_vector

    try:
        async with asyncio.timeout(limit):
            scores = await asyncio.to_thread(search)
    except ToolError:
        raise
    except TimeoutError:
        raise ToolError(f"searching took longer than {limit:g} s (the fixed limit for one call): search a "
                        "smaller index, or try again") from None
    except Exception as exc:  # torch, MPS and the Hub library raise their own types
        raise ToolError(f"searching with {stored['model']} failed: {type(exc).__name__}: {exc}: "
                        "try again or rebuild the index with embed_index") from exc
    best = np.argsort(-scores)[:k]
    hits: list[EmbedHit] = [{"path": chunks[i]["path"], "chunk": chunks[i]["chunk"],
                             "score": round(float(scores[i]), 4)} for i in best]
    kept, _ = _fit(hits)
    return {"hits": kept}


TOOLS = [tool_from_function(fn.__name__, fn) for fn in (ask_model, embed_index, embed_search)]


# what the tools need: optional libraries (the extras of pyproject.toml, imported with lazy_import)
# and programs that must be installed (found with system_program); tests/test_docs.py checks them
EXTRAS: dict[str, tuple[str, ...]] = {
    "embed_index": ("embeddings", "hf"),
    "embed_search": ("embeddings", "hf"),
}
