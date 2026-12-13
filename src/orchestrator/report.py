"""A human-readable report of every run: ``report.md`` in the run directory, optionally ``report.pdf``.

Outputs are rendered by shape: text that is already markdown goes in as written (its headings moved
below the report's own), lists of flat records become tables, other lists become bullets, objects
become labelled fields. Files the run left in the workspace are listed so a reader can find them.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from .tools.core import SHELL_TIMEOUT, part_file, run_process

_IMAGES_LUA = """
local workspace = os.getenv("ORCHESTRATOR_WORKSPACE")
function Image(img)
  local src = img.src
  -- a plain relative path: letters, digits, _ - . / only (no scheme, %-escapes, ~ or ..)
  local inside = src:find("^[%w_][%w_./-]*$") and not src:find("%.%.")
  if inside then
    img.src = workspace .. "/" .. src
    return img
  end
  return pandoc.Link(img.caption, src)
end
"""
_SHORT = 400  # longest input value quoted in full
_UNTRUSTED_MARKDOWN = ("markdown-raw_tex-raw_attribute-tex_math_dollars-tex_math_single_backslash"
                       "-tex_math_double_backslash")


class ReportError(RuntimeError):
    """The report could not be converted (for example, pandoc is not installed)."""


class ReportTimeout(ReportError):
    """pandoc (with the LaTeX engine it started) did not finish within the time limit."""


def write_report(name: str, description: str | None, inputs: dict[str, Any], outputs: dict[str, Any],
                 run_dir: Path, workspace: Path, *, seconds: float, tokens: int,
                 warnings: list[str], interrupted: bool = False) -> Path:
    """Write ``report.md`` for a finished run, or for one that was ``interrupted`` (it has no outputs),
    and return its path."""
    lines = [f"# {name}", ""]
    if description:
        lines += [description.strip(), ""]
    ended = f"interrupted after {seconds:.0f} s, before it finished" if interrupted else f"{seconds:.0f} s"
    lines += [f"Run {time.strftime('%Y-%m-%d %H:%M')}, {ended}, {tokens:,} tokens. "
              f"Full record: `{run_dir}`.", ""]
    if inputs:
        lines += ["## Inputs", ""]
        for key, value in inputs.items():
            text = value if isinstance(value, str) else repr(value)
            if len(text) > _SHORT:
                text = text[:_SHORT].rstrip() + f" ... ({len(text):,} characters)"
            lines.append(f"- **{key}**: {_one_line(text)}")
        lines.append("")
    for key, value in outputs.items():
        lines += [f"## {key.replace('_', ' ').capitalize()}", "", _render(value, level=3), ""]
    files = _files(workspace)
    if files:
        lines += ["## Files written", "", f"In `{workspace}`:", ""]
        lines += [f"- `{path}` ({size:,} bytes)" for path, size in files]
        lines.append("")
    if warnings:
        lines += ["## Warnings", ""] + [f"- {w}" for w in warnings] + [""]
    path = run_dir / "report.md"
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


async def report_pdf(markdown: Path, workspace: Path, *, timeout: float = SHELL_TIMEOUT) -> Path:
    """Convert a report to PDF with pandoc (which needs a LaTeX engine for PDF output). Images are
    drawn only from the run's ``workspace``; any other image becomes a link. The PDF is written to a
    part file that replaces ``<markdown>.pdf`` only on success, so an existing PDF survives a failure.
    pandoc and the programs it starts are stopped after ``timeout`` seconds (the tools' fixed limit),
    which is a ReportTimeout, and at once if the call is cancelled (Ctrl-C); their temporary files are
    kept in a folder that is removed either way. pandoc runs as a subprocess, so the event loop is
    free while it works."""
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        raise ReportError("PDF reports need pandoc (https://pandoc.org/installing.html); "
                          f"the markdown report is at {markdown}")
    out = markdown.with_suffix(".pdf")
    # Outputs can hold text from models and web pages. Raw LaTeX and TeX math are read as plain
    # text (either would reach the LaTeX engine, which can read local files), and --sandbox stops
    # pandoc itself reading any file but the report. The filter keeps the LaTeX engine from
    # embedding images from anywhere but the workspace.
    with tempfile.TemporaryDirectory() as tmp, part_file(out, ".pdf") as partial:
        lua = Path(tmp) / "images.lua"
        lua.write_text(_IMAGES_LUA)
        # TMPDIR: pandoc's own temporary files go in tmp, removed even when pandoc is killed;
        # run_process gives pandoc its own process group and kills the group (the LaTeX engine pandoc
        # started as well) on a timeout or when cancelled
        result = await run_process(
            [pandoc, "--sandbox", "-f", _UNTRUSTED_MARKDOWN, "--lua-filter", str(lua),
             str(markdown.resolve()), "-o", str(partial.resolve()), "-V", "geometry:margin=2.5cm"],
            Path.cwd(), timeout, env={"ORCHESTRATOR_WORKSPACE": str(workspace.resolve()), "TMPDIR": tmp})
        if result["timed_out"]:
            raise ReportTimeout(f"pandoc did not finish within {timeout:g} s (the fixed limit): shorten "
                                f"the document; the markdown is at {markdown}")
        if result["exit_code"] != 0:
            raise ReportError(f"pandoc could not make a PDF: {result['stderr'].strip()[:500]}")
    return out


# --------------------------------------------------------------------------- rendering
def _render(value: Any, level: int) -> str:
    if value is None:
        return "_none_"
    if isinstance(value, str):
        return _text(value, level)
    if isinstance(value, bool | int | float):
        return f"{value}"
    if isinstance(value, list):
        if not value:
            return "_none_"
        if all(isinstance(v, dict) and v and all(_scalar(x) for x in v.values()) for v in value):
            return _table(value)
        if all(_scalar(v) for v in value):
            return "\n".join(f"- {_one_line(_cell(v))}" for v in value)
        return "\n\n".join(f"{'#' * level} {i}\n\n{_render(v, level + 1)}" for i, v in enumerate(value, 1))
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            if _scalar(item) and not (isinstance(item, str) and "\n" in item):
                parts.append(f"- **{key}**: {_one_line(_cell(item))}")
            else:
                parts.append(f"\n{'#' * level} {key}\n\n{_render(item, level + 1)}\n")
        return "\n".join(parts).strip()
    return f"`{value!r}`"


def _text(text: str, level: int) -> str:
    """Markdown text under a heading of ``level - 1``: its own headings are moved below that."""
    out = []
    for line in text.strip().splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#"):
            hashes = len(stripped) - len(stripped.lstrip("#"))
            out.append("#" * min(hashes + level - 1, 6) + stripped[hashes:])
        else:
            out.append(line)
    return "\n".join(out)


def _table(rows: list[dict[str, Any]]) -> str:
    columns = list(dict.fromkeys(k for row in rows for k in row))
    head = "| " + " | ".join(columns) + " |\n|" + "-|" * len(columns)
    body = "\n".join("| " + " | ".join(_cell(row.get(c)).replace("|", "\\|") for c in columns) + " |"
                     for row in rows)
    return f"{head}\n{body}"


def _scalar(value: Any) -> bool:
    return value is None or isinstance(value, str | bool | int | float)


def _cell(value: Any) -> str:
    return "" if value is None else _one_line(str(value))


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _files(workspace: Path) -> list[tuple[str, int]]:
    if not workspace.is_dir():
        return []
    found = sorted((p.relative_to(workspace).as_posix(), p.stat().st_size)
                   for p in workspace.rglob("*") if p.is_file()
                   and not any(part.startswith(".") or part == "__pycache__"
                               for part in p.relative_to(workspace).parts))
    return found[:100]
