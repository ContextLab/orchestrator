"""Document tools: read PDFs, Word files and tables; convert documents; compile LaTeX."""

from __future__ import annotations

import copy
import csv
import dataclasses
import datetime
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, TypedDict

from .._lazy import lazy_import
from ..report import ReportError, ReportTimeout, report_pdf
from .core import (
    MAX_OUTPUT_CHARS,
    ToolContext,
    ToolError,
    ToolSpec,
    _truncate,
    run_process,
    system_program,
    tool_from_function,
)
from .files import _existing_file, _folder_entries, _lookup, _output_path, _read_utf8


class PdfPage(TypedDict):
    page: int
    text: str


class ReadPdfResult(TypedDict):
    pages: list[PdfPage]
    total_pages: int
    truncated: bool


class ReadDocxResult(TypedDict):
    text: str
    paragraphs: int


class HtmlToMarkdownResult(TypedDict):
    markdown: str


class OutputResult(TypedDict):
    output: str


class ReadTableResult(TypedDict):
    columns: list[str]
    rows: list[list[Any]]
    total_rows: int
    truncated: bool


class WriteTableResult(TypedDict):
    path: str
    rows: int


class LatexError(TypedDict):
    file: str
    line: int
    message: str


class CompileLatexResult(TypedDict):
    pdf: str
    errors: list[LatexError]
    warnings: int


MAX_CELL_CHARS = 500  # a longer table cell is cut to this
TABLE_SUFFIXES = (".csv", ".tsv", ".xlsx", ".parquet")
LATEX_ENGINES = ("pdflatex", "xelatex", "lualatex")
BIBLIOGRAPHY_MODES = ("auto", "bibtex", "biber", "none")
MAX_LATEX_FOLDER_ENTRIES = 200_000  # files and folders checked for links before a compile
# TeX's own writes may not leave the working folder nor go to a name with a part that starts with a dot,
# relative to that folder, a leading ./ aside (openout_any=p; lualatex's Lua code can get round it, with
# io.output or os.tmpdir); a working folder that is itself in a dot folder is fine; TeX may read any
# file (openin_any=a); set here, so the user's environment cannot change them
_TEX_ENV = {"openout_any": "p", "openin_any": "a"}
_FORMAT_ALIASES = {"md": "markdown", "tex": "latex", "htm": "html", "txt": "plain"}
_TEX_FLAGS = ["-no-shell-escape", "-interaction=nonstopmode", "-file-line-error"]
# a .tex name TeX reads as a file name: its command line is TeX input, so \, %, quotes and the like
# would be read as something else
_TEX_NAME = re.compile(r"[\w.+ -]+")  # (a dot first is refused before, with its own reason)
# a pandoc format name with +/- extensions; a value with '.' or '/' would name a Lua writer script
_FORMAT_NAME = re.compile(r"[a-z0-9_]+([+-][a-z0-9_]+)*")
_TEX_INSTALL = {"brew": "--cask mactex-no-gui", "apt": "texlive-latex-extra", "conda": "texlive-core"}
_TEX_TOOL_INSTALL = {"brew": "--cask mactex-no-gui", "apt": "texlive-binaries", "conda": "texlive-core"}
_LATEX_ERROR = re.compile(r"^(.+?):(\d+): (.*)$")
LATEX_DETAIL_CHARS = 500  # of TeX's messages in a failed compile's error
_LATEX_STOP = re.compile(r"^(! |\*\*\* )")  # what TeX says when it stops without a file:line: error


def _pandoc() -> str:
    return system_program("pandoc", brew="pandoc", apt="pandoc", conda="pandoc")


# ------------------------------------------------------------------------------ reading
def read_pdf(path: str, first_page: int = 1, last_page: int | None = None, *,
             context: ToolContext) -> ReadPdfResult:
    """Extract the text of a PDF in the workspace, page by page.

    ``first_page`` and ``last_page`` (1-based, inclusive) select a range; only those pages are read,
    so ask for a range of a long document. A ``last_page`` past the end stops at the last page.
    ``total_pages`` is the page count of the file. The text of all pages together is capped at about
    20 000 characters; ``truncated`` says pages or text were left out (ask for a later range)."""
    p = _existing_file(context, path)
    pypdf = lazy_import("pypdf", "documents", "reading PDFs")
    try:
        reader = pypdf.PdfReader(p)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ToolError(f"{path} is password-protected: remove the password and try again")
        total = len(reader.pages)
        if first_page < 1:
            raise ToolError(f"bad first_page {first_page}: pages count from 1")
        if first_page > total:
            raise ToolError(f"first_page {first_page} is past the end of {path}, which has {total} pages: "
                            f"use a first_page of at most {total}")
        last = total if last_page is None else min(last_page, total)
        if last < first_page:
            raise ToolError(f"bad page range {first_page}-{last_page}: last_page must be at least "
                            "first_page")
        pages: list[PdfPage] = []
        used = 0
        for number in range(first_page, last + 1):
            if used >= MAX_OUTPUT_CHARS:
                return {"pages": pages, "total_pages": total, "truncated": True}
            text = reader.pages[number - 1].extract_text()
            clipped = text[:MAX_OUTPUT_CHARS - used]
            pages.append({"page": number, "text": clipped})
            used += len(clipped)
            if len(clipped) < len(text):
                return {"pages": pages, "total_pages": total, "truncated": True}
        return {"pages": pages, "total_pages": total, "truncated": False}
    except ToolError:
        raise
    except Exception as exc:  # pypdf raises more than PyPdfError on broken files (TypeError, ValueError, ...)
        raise ToolError(f"{path} is not a readable PDF ({type(exc).__name__}: {str(exc)[:200]}): check "
                        "that it is a complete, valid PDF") from None


def read_docx(path: str, *, context: ToolContext) -> ReadDocxResult:
    """Read a Word (.docx) file in the workspace: its paragraphs, and tables as tab-separated rows, in
    document order. ``paragraphs`` counts the body's paragraphs (not table cells). The text is capped at
    about 20 000 characters."""
    p = _existing_file(context, path)
    docx = lazy_import("docx", "documents", "reading .docx files")
    try:
        document = docx.Document(str(p))
    except Exception as exc:
        raise ToolError(f"{path} is not a readable .docx file ({exc}): check that it is a Word "
                        ".docx, not an older .doc") from None
    lines: list[str] = []
    paragraphs = 0
    for item in document.iter_inner_content():
        if hasattr(item, "rows"):
            lines += ["\t".join(cell.text.replace("\n", " ") for cell in row.cells) for row in item.rows]
        else:
            paragraphs += 1
            lines.append(item.text)
    return {"text": _truncate("\n".join(lines)), "paragraphs": paragraphs}


def html_to_markdown(html: str | None = None, path: str | None = None, *,
                     context: ToolContext) -> HtmlToMarkdownResult:
    """Convert HTML to Markdown, dropping scripts and styles. Give exactly one of ``html`` (the HTML
    text) or ``path`` (an HTML file in the workspace). The Markdown is capped at about 20 000
    characters."""
    if (html is None) == (path is None):
        raise ToolError("give exactly one of html or path: pass the HTML text or an HTML file's path")
    if html is None:
        html = _read_utf8(_existing_file(context, path), path)  # type: ignore[arg-type]
    return {"markdown": _truncate(html_text_to_markdown(html))}


def html_text_to_markdown(html: str) -> str:
    """HTML text as Markdown, without scripts and styles and without a length cap."""
    from bs4 import BeautifulSoup

    markdownify = lazy_import("markdownify", "documents", "converting HTML to Markdown")
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return markdownify.markdownify(str(soup), heading_style="ATX").strip()


# ------------------------------------------------------------------------------ converting
async def convert_document(path: str, to: str, output: str, *, context: ToolContext) -> OutputResult:
    """Convert a document with pandoc, e.g. ``.docx`` to ``md`` or Markdown to ``docx`` or ``html``.

    The input format comes from the file's extension; ``to`` is a pandoc output format (``docx``,
    ``html``, ``markdown`` (or ``md``), ``latex``, ``odt``, ``epub``, ``plain`` ...). ``output`` is written
    in the workspace (an existing file is replaced). pandoc runs in its sandbox, so the document cannot pull
    in other files. PDF output is not offered here: use markdown_to_pdf."""
    pandoc = _pandoc()
    src = _existing_file(context, path)
    dst = _output_path(context, output, in_place=True, format_by_name=True)  # (pandoc writes it itself)
    # pandoc makes a PDF (running LaTeX) for a pdf format or for any output named *.pdf
    if to.lower().lstrip(".") in ("pdf", "beamer") or dst.suffix.lower() == ".pdf":
        raise ToolError(f"cannot make a PDF (to={to}, output={output}): "
                        "use markdown_to_pdf to make a PDF from Markdown")
    fmt = _FORMAT_ALIASES.get(to.lower(), to.lower())
    if not _FORMAT_NAME.fullmatch(fmt):
        raise ToolError(f"'{to}' is not a pandoc output format name: use one such as docx, html, "
                        "markdown or gfm+smart (`pandoc --list-output-formats`)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    result = await run_process([pandoc, "--sandbox", str(src), "-t", fmt, "-o", str(dst)],
                               context.workspace, context.shell_timeout)
    _check(result, f"pandoc could not convert {path} to {to}",
           "check the file and the format names (`pandoc --list-output-formats`)")
    return {"output": output}


async def markdown_to_pdf(path: str, output: str, *, context: ToolContext) -> OutputResult:
    """Make a PDF from a Markdown file in the workspace with pandoc and LaTeX.

    Raw LaTeX and TeX math in the Markdown are read as plain text, and images load only from the
    workspace. ``output`` is the PDF to write; an existing file is replaced only when the PDF is
    made, so it survives a failure or a timeout. The PDF is made next to the Markdown file and then
    moved to ``output``, so the Markdown file's folder must allow writing."""
    _pandoc()
    system_program("pdflatex", **_TEX_INSTALL)
    src = _existing_file(context, path)
    dst = _output_path(context, output, format_by_name=True)
    default = src.with_suffix(".pdf")  # where report_pdf writes
    default_name = str(default.relative_to(context.workspace.resolve()))
    if dst != default and _lookup(context, default, default_name, "written") is not None:
        raise ToolError(f"{default_name} already exists and would be overwritten: choose that name as the "
                        "output, or move or delete it first")
    _output_path(context, default_name)
    try:
        made = await report_pdf(src, context.workspace, timeout=context.shell_timeout)
    except ReportTimeout:
        raise ToolError(f"pandoc did not finish making a PDF of {path} within {context.shell_timeout:g} s "
                        "(the fixed limit): shorten the document, or split it into parts and convert "
                        "each") from None
    except ReportError as exc:
        raise ToolError(f"{exc}: fix the Markdown, or check that a LaTeX engine is installed") from None
    if made != dst:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(made, dst)
    return {"output": output}


def _check(result: dict[str, Any], what: str, fix: str) -> None:
    if result["timed_out"]:
        raise ToolError(f"{what}: {result['stderr']}: try a smaller input")
    if result["exit_code"] != 0:
        raise ToolError(f"{what}: {result['stderr'].strip()[:500]}: {fix}")


# ------------------------------------------------------------------------------ tables
def _cell(value: Any) -> Any:
    """A table value as JSON data: dates become ISO text, NaN becomes null, others text."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) else value if math.isfinite(value) else str(value)
    if isinstance(value, datetime.date | datetime.time):
        return value.isoformat()
    return str(value)


def _suffix(p: Path, name: str) -> str:
    if p.suffix.lower() not in TABLE_SUFFIXES:
        raise ToolError(f"unsupported table format '{p.suffix}' for {name}: use one of "
                        f"{', '.join(TABLE_SUFFIXES)}")
    return p.suffix.lower()


def _read_text_table(p: Path, delimiter: str, limit: int) -> tuple[list[str], list[list[Any]], int]:
    rows: list[list[Any]] = []
    total = 0
    with open(p, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=delimiter)
        columns = next(reader, [])
        for row in reader:
            if row:  # a blank line is not a row
                total += 1
                if len(rows) < limit:
                    rows.append(row)
    return columns, rows, total


def _read_xlsx(p: Path, sheet: str | None, name: str, limit: int) -> tuple[list[str], list[list[Any]], int]:
    openpyxl = lazy_import("openpyxl", "documents", "reading Excel files")
    workbook = openpyxl.load_workbook(p, read_only=True, data_only=True)
    try:
        if sheet is not None and sheet not in workbook.sheetnames:
            raise ToolError(f"{name} has no sheet '{sheet}': its sheets are {', '.join(workbook.sheetnames)}")
        rows_iter = (workbook[sheet] if sheet else workbook.worksheets[0]).iter_rows(values_only=True)
        columns = ["" if c is None else str(c) for c in next(rows_iter, ())]
        rows: list[list[Any]] = []
        total = 0
        for row in rows_iter:
            if any(c is not None for c in row):
                total += 1
                if len(rows) < limit:
                    rows.append(list(row))
        return columns, rows, total
    finally:
        workbook.close()


def _read_parquet(p: Path, limit: int) -> tuple[list[str], list[list[Any]], int]:
    pq = lazy_import("pyarrow.parquet", "documents", "reading Parquet files")
    parquet = pq.ParquetFile(p)
    rows: list[list[Any]] = []
    for batch in parquet.iter_batches(batch_size=min(limit, 65_536)):
        rows += [list(r) for r in zip(*(c.to_pylist() for c in batch.columns), strict=True)]
        if len(rows) >= limit:
            break
    return list(parquet.schema_arrow.names), rows[:limit], parquet.metadata.num_rows


def read_table(path: str, sheet: str | None = None, limit: int = 1000, *,
               context: ToolContext) -> ReadTableResult:
    """Read a table from a ``.csv``, ``.tsv``, ``.xlsx`` or ``.parquet`` file in the workspace.

    The first row (or the Parquet schema) gives ``columns``. At most ``limit`` rows come back in
    ``rows`` (lists of cell values; CSV and TSV cells are text) and ``total_rows`` is the full count.
    Within that the output is capped at about 20 000 characters (cells at 500) and ``truncated`` says
    rows or text were left out. ``sheet`` picks an .xlsx sheet by name (default: the first)."""
    suffix = _suffix(context.path(path), path)
    p = _existing_file(context, path)
    if limit < 1:
        raise ToolError(f"bad limit {limit}: use at least 1")
    if sheet is not None and suffix != ".xlsx":
        raise ToolError(f"sheet only applies to .xlsx files, not {path}: leave sheet out")
    try:
        if suffix in (".csv", ".tsv"):
            columns, rows, total = _read_text_table(p, "\t" if suffix == ".tsv" else ",", limit)
        elif suffix == ".xlsx":
            columns, rows, total = _read_xlsx(p, sheet, path, limit)
        else:
            columns, rows, total = _read_parquet(p, limit)
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"cannot read {path} ({exc}): check that it is a valid {suffix} file") from None
    kept: list[list[Any]] = []
    size = len(json.dumps(columns))
    truncated = False
    for row in rows:
        cells = [_cell(c) for c in row]
        clipped = [c[:MAX_CELL_CHARS] if isinstance(c, str) else c for c in cells]
        truncated |= clipped != cells
        size += len(json.dumps(clipped, ensure_ascii=False))
        if size > MAX_OUTPUT_CHARS:
            truncated = True
            break
        kept.append(clipped)
    return {"columns": columns, "rows": kept, "total_rows": total, "truncated": truncated}


def write_table(path: str, columns: list[str], rows: list[list[str]], *,
                context: ToolContext) -> WriteTableResult:
    """Write a table to a ``.csv``, ``.tsv``, ``.xlsx`` or ``.parquet`` file in the workspace (an
    existing file is replaced; folders are created).

    ``columns`` are the column names and ``rows`` a list of rows, each a list of cells (text, numbers,
    true/false or null) with one cell per column. Parquet needs one type per column."""
    p = _output_path(context, path, in_place=True, format_by_name=True)
    suffix = _suffix(p, path)
    for number, row in enumerate(rows, 1):
        if len(row) != len(columns):
            raise ToolError(f"row {number} has {len(row)} cells but there are {len(columns)} columns: "
                            "give every row one cell per column")
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        if suffix in (".csv", ".tsv"):
            with open(p, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f, delimiter="\t" if suffix == ".tsv" else ",")
                writer.writerow(columns)
                writer.writerows(rows)
        elif suffix == ".xlsx":
            openpyxl = lazy_import("openpyxl", "documents", "writing Excel files")
            workbook = openpyxl.Workbook()
            workbook.active.append(columns)
            for row in rows:
                workbook.active.append(row)
            workbook.save(p)
        else:
            pa = lazy_import("pyarrow", "documents", "writing Parquet files")
            pq = lazy_import("pyarrow.parquet", "documents", "writing Parquet files")
            arrays = [pa.array([row[i] for row in rows]) for i in range(len(columns))]
            pq.write_table(pa.Table.from_arrays(arrays, names=columns), p)
    except Exception as exc:
        raise ToolError(f"cannot write {path} ({exc}): check that every column holds one type of "
                        "value") from None
    return {"path": path, "rows": len(rows)}


# ------------------------------------------------------------------------------ LaTeX
def _latex_log(tex: Path, workspace: Path) -> tuple[list[LatexError], int, list[str]]:
    """The errors (from ``-file-line-error`` lines), the warning count and the lines starting ``!`` or
    ``***`` (an emergency stop has no file:line: line) in a run's ``.log``."""
    log = tex.with_suffix(".log")
    if not log.exists():
        return [], 0, []
    errors: list[LatexError] = []
    warnings = 0
    stops: list[str] = []
    for line in log.read_text(errors="replace").splitlines():
        if "Warning:" in line:
            warnings += 1
        if _LATEX_STOP.match(line):
            stops.append(line.lstrip("!* ").strip())
        if match := _LATEX_ERROR.match(line):
            file = (tex.parent / match[1]).resolve()
            name = str(file.relative_to(workspace.resolve())) if workspace.resolve() in file.parents \
                else match[1]
            errors.append({"file": name, "line": int(match[2]), "message": match[3].strip()})
    return errors, warnings, stops


def _latex_detail(errors: list[LatexError], stops: list[str]) -> str:
    """What a failed compile's error says: TeX's own ``!`` and ``***`` lines first (they say why it
    stopped, such as a file that was not found), then the file:line: errors, each once, in at most
    LATEX_DETAIL_CHARS characters (and a count of the rest)."""
    parts = list(dict.fromkeys([*stops, *(f"{e['file']}:{e['line']}: {e['message']}" for e in errors)]))
    shown: list[str] = []
    for part in parts:
        if shown and len("; ".join([*shown, part])) > LATEX_DETAIL_CHARS:
            return "; ".join(shown) + f"; ... ({len(parts) - len(shown)} more in the .log file)"
        shown.append(part[:LATEX_DETAIL_CHARS])
    return "; ".join(shown) or "see the .log file next to the source"


async def _tex(argv: list[str], context: ToolContext, cwd: Path) -> dict[str, Any]:
    result = await run_process(argv, cwd, context.shell_timeout, env=_TEX_ENV)
    if result["timed_out"]:
        raise ToolError(f"{Path(argv[0]).name} timed out after {context.shell_timeout:.0f}s: simplify the "
                        "document or compile it in parts")
    return result


async def compile_latex(path: str, engine: str = "pdflatex", bibliography: str = "auto", *,
                        context: ToolContext) -> CompileLatexResult:
    """Compile a ``.tex`` file in the workspace to a PDF next to it (auxiliary files stay there too).

    ``engine`` is ``pdflatex``, ``xelatex`` or ``lualatex``. The engine runs once; if that pass fails
    or reports errors, nothing more runs. Otherwise bibtex (or biber if the document uses biblatex)
    runs when it cites and makeindex when it makes an index; if either ran, the engine runs again to
    read their output, and then once more to settle references (two engine passes without them, three
    with them). ``bibliography`` (``auto``, ``bibtex``, ``biber`` or ``none``) picks the bibliography
    tool and ``none`` skips it. No program runs through a shell, shell escape is off and biber reads
    no ``biber.conf``. With ``pdflatex`` and ``xelatex``, TeX may not write outside the workspace nor
    to any name with a part that starts with a dot, relative to the document's folder (such as
    ``.hidden``, ``sub/.x`` or ``../x``; a leading ``./`` is allowed; it runs with ``openout_any=p``);
    a document in a dot folder, such as ``.scratch/p/q.tex``, is compiled and written there as usual.
    With ``lualatex`` neither holds: a document's Lua code (``\\directlua``) can write wherever the
    user can, for example with ``io.output`` or ``os.tmpdir``. Every engine can read any file the user
    can, and biber fetches any remote bibliography the document names
    (``\\addbibresource[location=remote]``) without the address checks of the web tools. TeX may
    write any file in the document's folder or below it, so before compiling, that folder is searched,
    with every folder of the workspace a link there leads to, and the compile is refused if any link
    found leads out of the workspace or cannot be followed (a loop of links), if a folder cannot be
    listed or entered, or if the search passes 200 000 files and folders. Folders (not links) below
    the document's folder whose names start with a dot (``.venv``, ``.scratch``, ``.git``) are not
    searched, which is sound for ``pdflatex`` and ``xelatex`` only, as TeX writes nothing inside them.
    The search is the same for ``lualatex``, where it still stops TeX's own writes going through a link
    by accident, but not a document's Lua code, which can write anywhere the user can, through links
    or not. Every link is checked whatever its name, and a folder a link leads to is searched whatever
    its own name. Links that stay in the workspace are allowed, and the compile can overwrite the files
    they reach. Not covered: a link made after the search (while the compile runs, say, by another
    process) and hard links, which look like ordinary files. The file name may use only letters,
    digits, spaces and ``. _ + -``, and may not start with a dot (the files the compile writes next to
    it would too).
    Returns the PDF's path, the errors as ``{file, line, message}`` and the number of warnings; a
    compile with errors can still give a PDF, but a PDF-less one raises."""
    if engine not in LATEX_ENGINES:
        raise ToolError(f"unknown engine '{engine}': use one of {', '.join(LATEX_ENGINES)}")
    if bibliography not in BIBLIOGRAPHY_MODES:
        raise ToolError(f"unknown bibliography '{bibliography}': use one of {', '.join(BIBLIOGRAPHY_MODES)}")
    engine_path = system_program(engine, **_TEX_INSTALL)
    tex = _existing_file(context, path)
    if tex.name.startswith("."):
        raise ToolError(f"the file name {tex.name!r} starts with a dot, and so would the files the compile "
                        "writes next to it (.aux, .log ...): rename the file so that it does not start "
                        "with a dot and compile again")
    if not _TEX_NAME.fullmatch(tex.name):
        raise ToolError(f"the file name {tex.name!r} has characters TeX would not read as a file name "
                        "(only letters, digits, spaces and . _ + - are allowed): rename the file and "
                        "compile again")
    _refuse_links_out(tex.parent, context.workspace.resolve())
    pdf = tex.with_suffix(".pdf")
    _output_path(context, str(pdf.relative_to(context.workspace.resolve())))  # and its .aux, .log ...
    pdf.unlink(missing_ok=True)  # a PDF left by an earlier compile must not pass for this one
    tex.with_suffix(".log").unlink(missing_ok=True)
    cwd = tex.parent
    # argv lists, never a shell; ./ so that a name like -x.tex is not read as an option
    run = [engine_path, *_TEX_FLAGS, f"./{tex.name}"]
    first = await _tex(run, context, cwd)
    if not tex.with_suffix(".log").exists():
        raise ToolError(f"{Path(engine_path).name} wrote no log for {path}, so it did not run through: "
                        "check that the document's folder can be written, and compile again")
    errors, _, _ = _latex_log(tex, context.workspace)
    # the helpers run only after a first pass that succeeded and wrote a log with no errors
    if first["exit_code"] == 0 and not errors:
        tool = None if bibliography == "none" else bibliography if bibliography != "auto" else (
            "biber" if tex.with_suffix(".bcf").exists() else
            "bibtex" if "\\bibdata" in _read_aux(tex) else None)
        helpers = []
        if tool == "biber":  # --noconf: a biber.conf in the folder could send its files anywhere
            helpers.append([system_program("biber", brew="biber", apt="biber", conda="biber"), "--noconf",
                            "--output-file", f"./{tex.stem}.bbl", "--logfile", f"./{tex.stem}",
                            f"./{tex.stem}"])
        elif tool:
            helpers.append([system_program(tool, **_TEX_TOOL_INSTALL), f"./{tex.stem}"])
        if tex.with_suffix(".idx").exists():  # only the document's own index (\makeindex)
            helpers.append([system_program("makeindex", **_TEX_TOOL_INSTALL), f"./{tex.stem}.idx"])
        for argv in helpers:
            await _tex(argv, context, cwd)
        if helpers:  # one pass to read what they made
            await _tex(run, context, cwd)
        await _tex(run, context, cwd)  # and one to settle references
    errors, warnings, stops = _latex_log(tex, context.workspace)
    if not pdf.exists():
        raise ToolError(f"LaTeX produced no PDF for {path} ({_latex_detail(errors, stops)}): fix the "
                        "errors and compile again")
    return {"pdf": str(pdf.relative_to(context.workspace.resolve())), "errors": errors,
            "warnings": warnings}


_LINK_FIX = ("put the document and its files in a folder of their own and compile again (or remove the "
             "link, if it is not needed)")


def _refuse_links_out(folder: Path, workspace: Path) -> None:
    """Refuse a link under ``folder`` that leads out of the workspace or cannot be followed: TeX may
    write any name in the folder or below it, and would write through the link. A link to a folder in
    the workspace is searched too (each folder once); a folder that cannot be listed or entered is
    refused, and
    so is a search of over MAX_LATEX_FOLDER_ENTRIES entries. A real folder whose name starts with a
    dot is not searched: TeX itself writes nothing inside it (openout_any=p in _TEX_ENV); lualatex's
    Lua code can write there and through any link, so for it the search only stops accidents. Links
    are checked whatever their names."""
    seen, visited, pending = 0, set(), [folder.resolve()]
    while pending:
        top = pending.pop()
        if top in visited:
            continue
        visited.add(top)
        try:
            entries = sorted(_folder_entries(top), key=lambda e: e.name, reverse=True)
        except OSError as exc:
            raise ToolError(f"{top.relative_to(workspace)} cannot be listed or entered ({exc.strerror}), "
                            "so it cannot be checked for links: make it readable, or move it out of the "
                            "document's folder") from None
        for entry in entries:
            seen += 1
            if seen > MAX_LATEX_FOLDER_ENTRIES:
                raise ToolError(f"the folder of the document holds over {MAX_LATEX_FOLDER_ENTRIES} files "
                                "and folders, too many to check for links: move the document and its "
                                "files into a folder of their own")
            path = Path(entry.path)
            if entry.is_symlink():
                try:  # Python 3.11 and 3.12 raise RuntimeError on a loop; later ones return a link
                    target = path.resolve()
                    loop = target.is_symlink()
                except (RuntimeError, OSError):
                    loop = True
                if loop:
                    raise ToolError(f"{path.relative_to(workspace)} is a link that cannot be followed (a "
                                    "loop of links), in a folder the compile may write to, so where the "
                                    f"compile could write through it cannot be checked: {_LINK_FIX}")
                if target != workspace and workspace not in target.parents:
                    raise ToolError(f"{path.relative_to(workspace)} is a link that leads outside the "
                                    "workspace, in a folder the compile may write to, so the compile "
                                    f"could write through it: {_LINK_FIX}")
                if target.is_dir():
                    pending.append(target)
            elif entry.is_dir(follow_symlinks=False) and not entry.name.startswith("."):
                pending.append(path)


def _read_aux(tex: Path) -> str:
    aux = tex.with_suffix(".aux")
    return aux.read_text(errors="replace") if aux.exists() else ""


def _write_table_tool() -> ToolSpec:
    """write_table's schema: a cell is text, a number, true/false or null."""
    spec = tool_from_function("write_table", write_table)
    parameters = copy.deepcopy(spec.parameters)
    parameters["properties"]["rows"]["items"]["items"] = {
        "anyOf": [{"type": t} for t in ("string", "number", "boolean", "null")]}
    return dataclasses.replace(spec, parameters=parameters)


TOOLS: list[ToolSpec] = [
    *(tool_from_function(fn.__name__, fn)
      for fn in (read_pdf, read_docx, html_to_markdown, convert_document, markdown_to_pdf, read_table,
                 compile_latex)),
    _write_table_tool(),
]
CODE: set[str] = {"convert_document", "markdown_to_pdf", "compile_latex"}  # run pandoc, TeX


# what the tools need: optional libraries (the extras of pyproject.toml, imported with lazy_import)
# and programs that must be installed (found with system_program); tests/test_docs.py checks them
EXTRAS: dict[str, tuple[str, ...]] = {
    "read_pdf": ("documents",),
    "read_docx": ("documents",),
    "html_to_markdown": ("documents",),
    "read_table": ("documents",),
    "write_table": ("documents",),
}
PROGRAMS: dict[str, tuple[str, ...]] = {
    "convert_document": ("pandoc",),
    "markdown_to_pdf": ("pandoc", "pdflatex"),
    "compile_latex": ("pdflatex", "xelatex", "lualatex", "bibtex", "biber", "makeindex"),
}
