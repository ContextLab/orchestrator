"""Every tool that takes a workspace path, against paths it cannot read, list, enter or write: real
files and folders locked with real chmod (and opened again afterwards), real tools.

The rule: a path the caller names that cannot be read, listed or entered is a ToolError
"<path> cannot be read (<reason>): ..." (never "no such file", never an empty result, never a raw
exception); one the tool would write that cannot be written is "<path> cannot be written (...)"; a file
or folder only met while walking a named folder is skipped. The tools are taken from the registry, so a
new tool with a path parameter fails ``test_every_path_parameter_is_in_the_table`` until it is added to
``ROWS`` or exempted in ``EXEMPT`` with a reason.

Cases (for a parameter of each role):
  file      a file the tool reads: file000 (mode 000), in444 / in000 (a file in a folder of mode 444, which
            can be listed but not entered, or 000), in111 (a file in a folder that can be entered but not
            listed: it can be read, so the tool must not fail for want of access)
  stat      a file the tool only looks at, moves or deletes: file000 works; in444 and in000 do not
  folder    a folder the tool lists: dir000, dir111, dir444; walk (a readable folder holding a readable
            file, a 000 file and 000, 111 and 444 folders: the tool works and leaves the locked ones out)
  any       a file or a folder: the file and the folder cases
  output    a file the tool writes: in555 / in444 / in000 (in a folder of that mode), under555 (in a
            folder to be made inside a 555 folder); inplace adds readonly (an existing file of mode 444)
  readonly  a file the tool changes where it is: readonly only
  outdir    a folder the tool writes files into: the output cases
Running as root, which permissions do not stop, skips the module.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from orchestrator.tools import BUILTIN_TOOLS, ToolContext, ToolError, models

pytestmark = pytest.mark.skipif(os.geteuid() == 0, reason="root is not stopped by file permissions")

# a parameter whose name says it holds a path; every such parameter of every tool must be in ROWS or EXEMPT
PATH_PARAM = re.compile(r"path|output|file|dir|src|dst|local|database")

EXEMPT = {
    ("hf_bucket", "path"): "a path inside the Hugging Face bucket, not in the workspace",
    ("hf_download", "filename"): "a file of the Hub repo, not of the workspace",
}

CASES = {
    "file": ("file000", "in444", "in000", "in111"),
    "stat": ("file000", "in444", "in000"),
    "folder": ("dir000", "dir111", "dir444", "walk"),
    "any": ("file000", "in444", "in000", "in111", "dir000", "dir111", "dir444", "walk"),
    "output": ("in555", "in444", "in000", "under555"),
    "inplace": ("in555", "in444", "in000", "under555", "readonly"),
    "readonly": ("readonly",),
    "outdir": ("in555", "in444", "in000", "under555"),
}


@dataclass
class Row:
    tool: str
    args: dict[str, Any]  # valid arguments: every path in them is a readable input or a writable output
    params: dict[str, str]  # path parameter -> role (see the module docstring)
    kind: str = "txt"  # the kind of file the path parameters hold (see make_file)
    files: dict[str, str] = field(default_factory=dict)  # inputs the base arguments name: name -> kind
    ctx: dict[str, Any] = field(default_factory=dict)  # ToolContext fields
    put: Callable[[dict[str, Any], str, str, str], None] | None = None  # (args, param, name, role)
    prefix: str = ""  # where the cases' files are made (the scratchpad's pad)
    variant: str = ""
    walk_skips: bool = True  # the tool itself walks a named folder (else a program walks it)

    @property
    def id(self) -> str:
        return self.tool + (f"[{self.variant}]" if self.variant else "")


def _patch_put(args: dict[str, Any], param: str, name: str, role: str) -> None:
    args["patch"] = (f"--- /dev/null\n+++ b/{name}\n@@ -0,0 +1 @@\n+new\n" if role != "file" else
                     f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-hello\n+bye\n")


def _git_put(args: dict[str, Any], param: str, name: str, role: str) -> None:
    args["args"] = json.dumps({"directory": name})


VISION = {"model": "nowhere:model", "model_accepts_images": True}  # a provider that does not exist

ROWS = [
    Row("read_file", {"path": "base.txt"}, {"path": "file"}),
    Row("edit_file", {"path": "base.txt", "old": "hello", "new": "bye"}, {"path": "file"}, variant="read"),
    Row("edit_file", {"path": "base.txt", "old": "hello", "new": "bye"}, {"path": "readonly"},
        variant="write"),
    Row("apply_patch", {}, {"patch": "file"}, put=_patch_put, variant="modify"),
    Row("apply_patch", {}, {"patch": "output"}, put=_patch_put, variant="create"),
    Row("find_files", {"pattern": "**/*", "path": "."}, {"path": "folder"}),
    Row("search_files", {"pattern": "hello", "path": "."}, {"path": "any"}),
    Row("move_file", {"src": "base.txt", "dst": "moved.txt"}, {"src": "stat", "dst": "output"},
        files={"base.txt": "txt"}),
    Row("copy_file", {"src": "base.txt", "dst": "copied.txt"}, {"src": "file", "dst": "output"},
        files={"base.txt": "txt"}),
    Row("delete_file", {"path": "base.txt", "recursive": True}, {"path": "stat"}),
    Row("delete_file", {"path": "base.txt", "recursive": True}, {"path": "folder"}, variant="folder"),
    Row("file_info", {"path": "base.txt"}, {"path": "stat"}),
    Row("write_file", {"path": "new.txt", "content": "x"}, {"path": "inplace"}),
    Row("list_files", {"path": "."}, {"path": "folder"}),
    Row("sql_query", {"sql": "select 1", "files": ["base.csv"], "database": "base.db"},
        {"files": "file"}, kind="csv", files={"base.db": "db"}, variant="files"),
    Row("sql_query", {"sql": "select 1", "files": ["base.csv"], "database": "base.db"},
        {"database": "file"}, kind="db", files={"base.csv": "csv"}, variant="database"),
    Row("describe_table", {"path": "base.csv"}, {"path": "file"}, kind="csv"),
    Row("read_table", {"path": "base.csv"}, {"path": "file"}, kind="csv"),
    Row("json_query", {"expression": "a", "path": "base.json"}, {"path": "file"}, kind="json"),
    Row("stats", {"test": "describe", "path": "base.csv", "columns": ["a"]}, {"path": "file"}, kind="csv"),
    Row("plot", {"kind": "hist", "x": "a", "path": "base.csv", "output": "plot.png"}, {"path": "file"},
        kind="csv", variant="path"),
    Row("plot", {"kind": "hist", "x": "a", "path": "base.csv", "output": "plot.png"}, {"output": "output"},
        kind="png", files={"base.csv": "csv"}, variant="output"),
    Row("write_table", {"path": "t.csv", "columns": ["a"], "rows": [["1"]]}, {"path": "output"}, kind="csv"),
    Row("read_pdf", {"path": "base.pdf"}, {"path": "file"}, kind="pdf"),
    Row("read_docx", {"path": "base.docx"}, {"path": "file"}, kind="docx"),
    Row("html_to_markdown", {"path": "base.html"}, {"path": "file"}, kind="html"),
    Row("convert_document", {"path": "base.md", "to": "html", "output": "out.html"}, {"path": "file"},
        kind="md", variant="path"),
    Row("convert_document", {"path": "base.md", "to": "html", "output": "out.html"},
        {"output": "output"}, kind="html", files={"base.md": "md"}, variant="output"),
    Row("markdown_to_pdf", {"path": "base.md", "output": "out.pdf"}, {"path": "file"}, kind="md",
        variant="path"),
    Row("markdown_to_pdf", {"path": "base.md", "output": "out.pdf"}, {"output": "output"}, kind="pdf",
        files={"base.md": "md"}, variant="output"),
    Row("compile_latex", {"path": "base.tex"}, {"path": "file"}, kind="tex"),
    Row("view_image", {"path": "base.png"}, {"path": "file"}, kind="png", ctx=VISION),
    Row("image_edit", {"path": "base.png", "output": "out.png", "rotate": 90}, {"path": "file"},
        kind="png", variant="path"),
    Row("image_edit", {"path": "base.png", "output": "out.png", "rotate": 90}, {"output": "output"},
        kind="png", files={"base.png": "png"}, variant="output"),
    Row("ocr", {"path": "base.png"}, {"path": "file"}, kind="png"),
    Row("generate_image", {"prompt": "a cat", "output": "gen.png"}, {"output": "output"}, kind="png"),
    Row("generate_video", {"prompt": "a cat", "output": "gen.mp4"}, {"output": "output"}, kind="mp4"),
    Row("video_frames", {"path": "base.mp4", "output_dir": "frames"}, {"path": "file"}, kind="mp4",
        variant="path"),
    Row("video_frames", {"path": "base.mp4", "output_dir": "frames"}, {"output_dir": "outdir"},
        kind="mp4", files={"base.mp4": "mp4"}, variant="output_dir"),
    Row("video_edit", {"action": "concat", "path": "base.mp4", "paths": ["two.mp4"], "output": "out.mp4"},
        {"path": "file"}, kind="mp4", files={"two.mp4": "mp4"}, variant="path"),
    Row("video_edit", {"action": "concat", "path": "base.mp4", "paths": ["two.mp4"], "output": "out.mp4"},
        {"paths": "file"}, kind="mp4", files={"base.mp4": "mp4"}, variant="paths"),
    Row("video_edit", {"action": "concat", "path": "base.mp4", "paths": ["two.mp4"], "output": "out.mp4"},
        {"output": "output"}, kind="mp4", files={"base.mp4": "mp4", "two.mp4": "mp4"}, variant="output"),
    # a bad model name is refused only after the file is checked, so no model is downloaded
    Row("transcribe", {"path": "base.mp4", "model": "not a model"}, {"path": "file"}, kind="mp4"),
    Row("describe_video", {"path": "base.mp4", "question": "what is shown?", "frames": 1},
        {"path": "file"}, kind="mp4", ctx=VISION),
    Row("download_file", {"url": "https://example.invalid/x", "path": "dl.bin"}, {"path": "output"}),
    # no url: no page is open, which is found only after the output is checked (nothing is launched)
    Row("browser", {"action": "screenshot", "output": "shot.png"}, {"output": "output"}, kind="png"),
    Row("hf_download", {"repo_id": "nobody/none"}, {"path": "outdir"}),
    Row("hf_bucket", {"action": "upload", "bucket": "nobody/none", "path": "x.txt", "local": "base.txt"},
        {"local": "file"}, variant="upload"),
    Row("hf_bucket", {"action": "download", "bucket": "nobody/none", "path": "x.txt", "local": "got.txt"},
        {"local": "output"}, variant="download"),
    Row("download_dataset", {"id": "nobody/none", "path": "ds"}, {"path": "outdir"}),
    Row("run_notebook", {"path": "base.ipynb"}, {"path": "file"}, kind="ipynb"),
    Row("run_tests", {"path": "test_base.py"}, {"path": "any"}, kind="py", walk_skips=False),
    Row("lint", {"path": "base.py"}, {"path": "any"}, kind="py", walk_skips=False),
    # a model id that does not exist: the files are read before the model is looked up
    Row("embed_index", {"paths": ["base.txt"], "model": "nobody/no-such-model"}, {"paths": "any"}),
    Row("scratchpad", {"action": "read", "path": "base.txt"}, {"path": "file"}, prefix=".scratch/run",
        variant="read"),
    Row("scratchpad", {"action": "write", "path": "base.txt", "text": "x"}, {"path": "output"},
        prefix=".scratch/run", variant="write"),
    Row("git", {"action": "status"}, {"directory": "folder"}, put=_git_put, walk_skips=False),
]

# parameters found in the arguments (not the signature): apply_patch's patch names its files and git's
# args name its directory
NOT_IN_SIGNATURE = {("apply_patch", "patch"), ("git", "directory")}


# ------------------------------------------------------------------------------ files of each kind
_MP4: list[bytes] = []


def _mp4() -> bytes:
    if not _MP4:
        out = Path(os.environ.get("TMPDIR", "/tmp")) / f"y1-{os.getpid()}.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc=duration=1:size=64x48:rate=5", "-f", "lavfi", "-i",
                        "sine=duration=1", "-shortest", "-pix_fmt", "yuv420p", str(out)], check=True)
        _MP4.append(out.read_bytes())
        out.unlink()
    return _MP4[0]


EXT = {"txt": "txt", "csv": "csv", "json": "json", "db": "db", "pdf": "pdf", "docx": "docx",
       "html": "html", "md": "md", "tex": "tex", "png": "png", "mp4": "mp4", "ipynb": "ipynb", "py": "py"}


def make_file(p: Path, kind: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    if kind == "db":
        con = sqlite3.connect(p)
        con.execute("create table t (a)")
        con.commit()
        con.close()
    elif kind == "pdf":
        import pypdf

        writer = pypdf.PdfWriter()
        writer.add_blank_page(72, 72)
        with open(p, "wb") as f:
            writer.write(f)
    elif kind == "docx":
        import docx

        document = docx.Document()
        document.add_paragraph("hello")
        document.save(str(p))
    elif kind == "png":
        from PIL import Image

        Image.new("RGB", (16, 16), "white").save(p)
    elif kind == "mp4":
        p.write_bytes(_mp4())
    elif kind == "ipynb":
        import nbformat

        nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("1 + 1")]), str(p))
    else:
        p.write_text({"txt": "hello\n", "csv": "a,b\n1,2\n3,4\n", "json": '{"a": 1}',
                      "html": "<p>hello</p>", "md": "# hello\n",
                      "tex": "\\documentclass{article}\\begin{document}hello\\end{document}\n",
                      "py": "def test_ok():\n    assert True\n"}[kind])


# ------------------------------------------------------------------------------ the cases
@pytest.fixture
def locked():
    """chmod paths, and open them again (folders 755, files 644) afterwards, innermost last."""
    done: list[Path] = []

    def lock(p: Path, mode: int) -> None:
        os.chmod(p, mode)
        done.append(p)

    yield lock
    for p in reversed(done):
        try:
            os.chmod(p, 0o755 if p.is_dir() else 0o644)
        except FileNotFoundError:  # moved or deleted by the tool
            pass


def build_case(ws: Path, case: str, kind: str, lock: Callable[[Path, int], None]) -> tuple[str, str]:
    """Make what ``case`` needs under ``ws``; return the name to pass and the expected outcome: read
    (the name cannot be read), written (cannot be written), deleted, or ok (works, or fails for a
    reason that is not access)."""
    ext = EXT.get(kind, "bin")
    if case == "file000":
        make_file(ws / f"locked.{ext}", kind)
        lock(ws / f"locked.{ext}", 0)
        return f"locked.{ext}", "read"
    if case in ("in444", "in000", "in111"):
        folder = ws / f"d{case[2:]}"
        make_file(folder / f"f.{ext}", kind)
        lock(folder, int(case[2:], 8))
        return f"d{case[2:]}/f.{ext}", "ok" if case == "in111" else "read"
    if case in ("dir000", "dir111", "dir444"):
        folder = ws / f"d{case[3:]}"
        make_file(folder / f"f.{ext}", kind)
        lock(folder, int(case[3:], 8))
        return f"d{case[3:]}", "read"
    if case == "walk":
        folder = ws / "walk"
        make_file(folder / f"ok.{ext}", kind)
        make_file(folder / f"locked.{ext}", kind)
        lock(folder / f"locked.{ext}", 0)
        for mode in ("000", "111", "444"):
            make_file(folder / f"d{mode}" / f"f.{ext}", kind)
            lock(folder / f"d{mode}", int(mode, 8))
        return "walk", "ok"
    raise AssertionError(case)


def build_output_case(ws: Path, case: str, kind: str | None,
                      lock: Callable[[Path, int], None]) -> tuple[str, str]:
    """As build_case, for a file of ``kind`` (None: a folder) that the tool writes."""
    suffix = f".{EXT.get(kind, 'bin')}" if kind else ""
    if case == "readonly":
        make_file(ws / f"ro{suffix}", kind or "txt")
        lock(ws / f"ro{suffix}", 0o444)
        return f"ro{suffix}", "written"
    mode = {"in555": "555", "in444": "444", "in000": "000", "under555": "555"}[case]
    folder = ws / f"o{mode}"
    folder.mkdir(parents=True, exist_ok=True)
    lock(folder, int(mode, 8))
    return (f"o{mode}/new/out{suffix}" if case == "under555" else f"o{mode}/out{suffix}"), "written"


def _params():
    for row in ROWS:
        for param, role in row.params.items():
            for case in CASES[role]:
                yield pytest.param(row, param, role, case, id=f"{row.id}-{param}-{case}")


def run_tool(row: Row, ctx: ToolContext, args: dict[str, Any]) -> tuple[str, Any]:
    try:
        return "ok", asyncio.run(BUILTIN_TOOLS[row.tool].fn(ctx, **args))
    except ToolError as exc:
        return "error", str(exc)
    except Exception as exc:  # what the rule forbids: shown in the assertion
        return "raw", f"{type(exc).__name__}: {exc}"


@pytest.mark.parametrize(("row", "param", "role", "case"), list(_params()))
def test_a_path_that_cannot_be_used_is_named_in_a_tool_error(tmp_path, locked, monkeypatch, row, param,
                                                            role, case):
    monkeypatch.delenv("HF_TOKEN", raising=False)  # hf_bucket upload must never send anything
    ws = tmp_path / "ws"
    ws.mkdir()
    ctx = ToolContext(ws, data_dir=tmp_path / "data", **row.ctx)
    base = ws / row.prefix
    for name, kind in row.files.items():
        make_file(base / name, kind)
    if role in ("output", "inplace", "readonly", "outdir"):
        name, expected = build_output_case(base, case, None if role == "outdir" else row.kind, locked)
    else:
        name, expected = build_case(base, case, row.kind, locked)
    if role == "stat" and case == "file000":
        expected = "ok"  # looking at, moving or deleting a file does not read it
    if row.id == "delete_file[folder]":
        expected = "deleted"  # a folder that cannot be listed or emptied
    args = dict(row.args)
    if row.put:
        row.put(args, param, name, role)
    elif isinstance(args.get(param), list):
        args[param] = [name]
    else:
        args[param] = name
    outcome, value = run_tool(row, ctx, args)
    shown = f"{row.id} {param}={name!r} ({case}): {outcome}: {value}"
    print(shown)
    if expected in ("read", "written", "deleted"):
        assert outcome == "error", shown
        assert re.match(rf"{re.escape(name)} cannot be {expected} \([^)]+\): check ", value), shown
        return
    assert outcome != "raw", shown
    if outcome == "error":
        assert not re.search(r"cannot be read|no such file|does not exist|not a file in", value, re.I), shown
    if case == "walk" and row.walk_skips:
        check_walk(row, ctx, outcome, value)


def check_walk(row: Row, ctx: ToolContext, outcome: str, value: Any) -> None:
    """The walked folder's one readable file is used, and nothing locked in it is."""
    ok = f"walk/ok.{EXT.get(row.kind, 'bin')}"
    if row.tool == "embed_index":  # the model is not found; the files it would index:
        assert outcome == "error" and "nobody/no-such-model" in value, value
        found, skipped = models._file_chunks(ctx, ["walk"])
        assert {c["path"] for c in found} == {ok} and skipped == 4, (found, skipped)
        return
    assert outcome == "ok", value
    if row.tool in ("find_files", "list_files"):
        assert value["files"] == [ok], value
    elif row.tool == "search_files":
        assert [m["file"] for m in value["matches"]] == [ok], value
    else:
        raise AssertionError(f"no walk check for {row.tool}")


def test_every_path_parameter_is_in_the_table():
    """A tool with a parameter named like a path must have a row for it here, or an exemption with a
    reason; and every row must name a real tool and parameter."""
    covered = {(row.tool, param) for row in ROWS for param in row.params}
    missing = [(name, p) for name, spec in BUILTIN_TOOLS.items() for p in spec.parameters["properties"]
               if PATH_PARAM.search(p) and (name, p) not in covered and (name, p) not in EXEMPT]
    assert not missing, f"path parameters with no row and no exemption: {missing}"
    stale = [(t, p) for t, p in covered | set(EXEMPT) if t not in BUILTIN_TOOLS
             or (p not in BUILTIN_TOOLS[t].parameters["properties"] and (t, p) not in NOT_IN_SIGNATURE)]
    assert not stale, f"rows or exemptions for parameters that do not exist: {stale}"


# tools whose output's extension picks the format it is written in: (tool, base args, output parameter,
# output extension, inputs to make)
FORMAT_BY_NAME = [
    ("video_edit", {"action": "trim", "path": "base.mp4", "end": 0.5}, "output", "mp4", {"base.mp4": "mp4"}),
    ("generate_video", {"prompt": "a cat"}, "output", "mp4", {}),
    ("image_edit", {"path": "base.png", "rotate": 90}, "output", "png", {"base.png": "png"}),
    ("generate_image", {"prompt": "a cat"}, "output", "png", {}),
    ("plot", {"kind": "hist", "x": "a", "path": "base.csv"}, "output", "png", {"base.csv": "csv"}),
    ("browser", {"action": "screenshot"}, "output", "png", {}),
    ("write_table", {"columns": ["a"], "rows": [["1"]]}, "path", "csv", {}),
    ("convert_document", {"path": "base.md", "to": "html"}, "output", "html", {"base.md": "md"}),
    ("markdown_to_pdf", {"path": "base.md"}, "output", "pdf", {"base.md": "md"}),
]


@pytest.mark.parametrize(("tool", "args", "param", "ext", "inputs"), FORMAT_BY_NAME,
                         ids=[row[0] for row in FORMAT_BY_NAME])
def test_an_output_link_to_a_file_of_another_extension_is_refused(tmp_path, monkeypatch, tool, args, param,
                                                                  ext, inputs):
    """``out.<ext>`` is a link in the workspace to ``evil.sh``: the tool picks the format by the name it
    was given, but would write the file the link leads to, so it must refuse, and leave evil.sh as it
    was."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ws = tmp_path / "ws"
    ws.mkdir()
    for name, kind in inputs.items():
        make_file(ws / name, kind)
    script = "#!/bin/sh\necho planted\n"
    (ws / "evil.sh").write_text(script)
    (ws / f"out.{ext}").symlink_to("evil.sh")
    ctx = ToolContext(ws, data_dir=tmp_path / "data")
    outcome, value = run_tool(Row(tool, {}, {}), ctx, {**args, param: f"out.{ext}"})
    print(f"{tool}: {outcome}: {value}")
    assert outcome == "error" and value.startswith(f"out.{ext} is a link to evil.sh"), value
    assert (ws / "evil.sh").read_text() == script and (ws / f"out.{ext}").is_symlink()
