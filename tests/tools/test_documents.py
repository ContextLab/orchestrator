"""Document tools: real PDFs, docx, HTML, tables, pandoc and LaTeX runs in a temporary workspace."""

import asyncio
import datetime
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from orchestrator.report import report_pdf
from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError
from orchestrator.tools.core import MAX_OUTPUT_CHARS

NEEDS_PANDOC = "pandoc is not installed: brew install pandoc"
NEEDS_TEX = "pdflatex is not installed: brew install --cask mactex-no-gui"


def call(ctx: ToolContext, name: str, **args):
    return asyncio.run(BUILTIN_TOOLS[name].fn(ctx, **args))


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "ws").mkdir()
    return ToolContext(tmp_path / "ws")


def need(program: str, hint: str) -> None:
    if shutil.which(program) is None:
        pytest.skip(hint)


def make_pdf(ctx: ToolContext, name: str, markdown: str) -> Path:
    need("pandoc", NEEDS_PANDOC)
    need("pdflatex", NEEDS_TEX)
    md = ctx.workspace / f"{name}.md"
    md.write_text(markdown)
    return asyncio.run(report_pdf(md, ctx.workspace))


def pdftotext(pdf: Path) -> str:
    need("pdftotext", "pdftotext is not installed: brew install poppler")
    return subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True).stdout


# --------------------------------------------------------------------------- registry
def test_registered_and_code_membership():
    names = {"read_pdf", "read_docx", "html_to_markdown", "convert_document", "markdown_to_pdf",
             "read_table", "write_table", "compile_latex"}
    assert names <= set(BUILTIN_TOOLS)
    assert {"convert_document", "markdown_to_pdf", "compile_latex"} <= CODE_TOOLS
    assert not ({"read_pdf", "read_docx", "html_to_markdown", "read_table", "write_table"} & CODE_TOOLS)


def test_write_table_schema_takes_mixed_cells():
    items = BUILTIN_TOOLS["write_table"].parameters["properties"]["rows"]["items"]["items"]
    assert {"type": "number"} in items["anyOf"] and {"type": "string"} in items["anyOf"]


# --------------------------------------------------------------------------- read_pdf
def test_read_pdf_returns_text_of_report_pdf(ctx):
    pdf = make_pdf(ctx, "doc", "# Findings\n\nThe quick brown fox jumps over the lazy dog.\n")
    out = call(ctx, "read_pdf", path=pdf.name)
    assert out["total_pages"] == 1
    assert out["pages"][0]["page"] == 1
    assert "quick brown fox" in out["pages"][0]["text"]


def test_read_pdf_page_range_of_a_600_page_pdf(ctx):
    from pypdf import PdfReader, PdfWriter

    one = make_pdf(ctx, "one", "page text " * 50)
    writer = PdfWriter()
    for _ in range(600):
        writer.append(PdfReader(str(one)))
    with open(ctx.workspace / "big.pdf", "wb") as f:
        writer.write(f)
    first = call(ctx, "read_pdf", path="big.pdf", last_page=2)
    assert first["total_pages"] == 600
    assert [p["page"] for p in first["pages"]] == [1, 2]
    last = call(ctx, "read_pdf", path="big.pdf", first_page=599, last_page=600)
    assert [p["page"] for p in last["pages"]] == [599, 600]
    whole = call(ctx, "read_pdf", path="big.pdf")  # the whole document is capped, and says so
    assert whole["truncated"] and 0 < len(whole["pages"]) < 600
    assert sum(len(p["text"]) for p in whole["pages"]) <= MAX_OUTPUT_CHARS


def minimal_pdf(content: bytes) -> bytes:
    """A one-page PDF, written by hand, whose page shows the content stream ``content``."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def test_read_pdf_turns_any_parse_failure_into_a_tool_error(ctx):
    """A font operand that is an array makes pypdf raise a TypeError (not a PdfReadError) while
    extracting text: read_pdf must still raise ToolError, so fetch_paper goes on to the next URL."""
    (ctx.workspace / "good.pdf").write_bytes(minimal_pdf(b"BT /F1 24 Tf 72 700 Td (Hello) Tj ET"))
    assert call(ctx, "read_pdf", path="good.pdf")["pages"][0]["text"] == "Hello"
    (ctx.workspace / "bad.pdf").write_bytes(minimal_pdf(b"BT [1] 24 Tf 72 700 Td (Hello) Tj ET"))
    with pytest.raises(ToolError, match="bad.pdf is not a readable PDF .*TypeError"):
        call(ctx, "read_pdf", path="bad.pdf")


def test_read_pdf_bad_ranges_and_files(ctx):
    pdf = make_pdf(ctx, "doc", "hello")
    with pytest.raises(ToolError, match="first_page"):
        call(ctx, "read_pdf", path=pdf.name, first_page=0)
    with pytest.raises(ToolError, match="past the end"):
        call(ctx, "read_pdf", path=pdf.name, first_page=5)
    with pytest.raises(ToolError, match="last_page"):
        call(ctx, "read_pdf", path=pdf.name, first_page=1, last_page=0)
    with pytest.raises(ToolError, match="no such file"):
        call(ctx, "read_pdf", path="missing.pdf")
    (ctx.workspace / "fake.pdf").write_text("not a pdf")
    with pytest.raises(ToolError, match="not a readable PDF"):
        call(ctx, "read_pdf", path="fake.pdf")
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "read_pdf", path="../x.pdf")


# --------------------------------------------------------------------------- read_docx
def test_read_docx_paragraphs_and_tables(ctx):
    import docx

    d = docx.Document()
    d.add_heading("Title", 1)
    d.add_paragraph("First paragraph.")
    table = d.add_table(rows=2, cols=2)
    for i, cell in enumerate(table.rows[0].cells):
        cell.text = f"h{i}"
    for i, cell in enumerate(table.rows[1].cells):
        cell.text = f"v{i}"
    d.add_paragraph("After the table.")
    d.save(ctx.workspace / "a.docx")
    out = call(ctx, "read_docx", path="a.docx")
    assert out["paragraphs"] == 3  # the body's paragraphs; table cells are not counted
    assert out["text"].splitlines() == ["Title", "First paragraph.", "h0\th1", "v0\tv1", "After the table."]


def test_read_docx_errors_and_cap(ctx):
    import docx

    (ctx.workspace / "bad.docx").write_text("not a docx")
    with pytest.raises(ToolError, match="not a readable .docx"):
        call(ctx, "read_docx", path="bad.docx")
    d = docx.Document()
    for _ in range(3000):
        d.add_paragraph("long paragraph of text " * 3)
    d.save(ctx.workspace / "long.docx")
    out = call(ctx, "read_docx", path="long.docx")
    assert out["paragraphs"] == 3000
    assert "characters omitted" in out["text"] and len(out["text"]) < MAX_OUTPUT_CHARS + 100


# --------------------------------------------------------------------------- html_to_markdown
def test_html_to_markdown_from_string_and_path(ctx):
    html = ("<html><head><style>p{}</style></head><body><h1>Head</h1><p>Some <b>bold</b> and "
            "<a href='https://x.org'>a link</a>.</p><script>alert(1)</script><ul><li>one</li></ul>"
            "</body></html>")
    md = call(ctx, "html_to_markdown", html=html)["markdown"]
    assert "# Head" in md and "**bold**" in md and "[a link](https://x.org)" in md and "* one" in md
    assert "alert" not in md and "p{}" not in md
    (ctx.workspace / "p.html").write_text(html)
    assert call(ctx, "html_to_markdown", path="p.html")["markdown"] == md


def test_html_to_markdown_needs_exactly_one_source(ctx):
    with pytest.raises(ToolError, match="exactly one"):
        call(ctx, "html_to_markdown")
    with pytest.raises(ToolError, match="exactly one"):
        call(ctx, "html_to_markdown", html="<p>x</p>", path="p.html")


# --------------------------------------------------------------------------- convert_document
def test_convert_document_markdown_to_docx_and_back(ctx):
    need("pandoc", NEEDS_PANDOC)
    (ctx.workspace / "in.md").write_text("# Title\n\nHello **world**.\n")
    out = call(ctx, "convert_document", path="in.md", to="docx", output="out/x.docx")
    assert out == {"output": "out/x.docx"}
    assert "Hello world." in call(ctx, "read_docx", path="out/x.docx")["text"]
    call(ctx, "convert_document", path="out/x.docx", to="md", output="back.md")
    assert "Hello **world**." in (ctx.workspace / "back.md").read_text()


def test_convert_document_errors(ctx):
    need("pandoc", NEEDS_PANDOC)
    (ctx.workspace / "in.md").write_text("hi")
    with pytest.raises(ToolError, match="markdown_to_pdf"):
        call(ctx, "convert_document", path="in.md", to="pdf", output="o.pdf")
    for fmt, name in (("latex", "o.pdf"), ("html", "o.PDF"), ("typst", "o.Pdf")):
        with pytest.raises(ToolError, match="markdown_to_pdf"):
            call(ctx, "convert_document", path="in.md", to=fmt, output=name)
        assert not (ctx.workspace / name).exists()
    with pytest.raises(ToolError, match="no such file"):
        call(ctx, "convert_document", path="nope.md", to="html", output="o.html")
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "convert_document", path="in.md", to="html", output="../o.html")
    with pytest.raises(ToolError, match="pandoc could not convert"):
        call(ctx, "convert_document", path="in.md", to="nosuchformat", output="o.x")


@pytest.mark.parametrize("to", ["evil.lua", "./evil.lua", "sub/evil.lua", "-L"])
def test_convert_document_takes_only_format_names(ctx, to):
    """pandoc reads a ``-t`` value with '.' or '/' as a Lua writer script and runs it."""
    need("pandoc", NEEDS_PANDOC)
    (ctx.workspace / "in.md").write_text("# hi\n")
    lua = 'local f = io.open("lua_ran", "w"); f:write("x"); f:close()\nfunction Writer() return "" end\n'
    (ctx.workspace / "evil.lua").write_text(lua)
    (ctx.workspace / "sub").mkdir(exist_ok=True)
    (ctx.workspace / "sub" / "evil.lua").write_text(lua)
    with pytest.raises(ToolError, match=r"is not a pandoc output format name"):
        call(ctx, "convert_document", path="in.md", to=to, output="out.txt")
    assert not (ctx.workspace / "lua_ran").exists()
    assert call(ctx, "convert_document", path="in.md", to="gfm+smart", output="ok.md")


@pytest.mark.parametrize("to", ["HTML", "Docx", "MD"])
def test_convert_document_takes_format_names_in_any_case(ctx, to):
    """pandoc reads -t values in any case; so does the tool."""
    need("pandoc", NEEDS_PANDOC)
    (ctx.workspace / "in.md").write_text("# Title\n\nHello **world**.\n")
    out = call(ctx, "convert_document", path="in.md", to=to, output=f"out.{to.lower()}")
    print(out, (ctx.workspace / out["output"]).stat().st_size)
    assert (ctx.workspace / out["output"]).stat().st_size > 0


def test_a_refused_format_leaves_no_output_folder(ctx):
    need("pandoc", NEEDS_PANDOC)
    (ctx.workspace / "in.md").write_text("hi")
    with pytest.raises(ToolError, match=r"is not a pandoc output format name"):
        call(ctx, "convert_document", path="in.md", to="evil.lua", output="new/folder/out.txt")
    print(sorted(p.name for p in ctx.workspace.iterdir()))
    assert not (ctx.workspace / "new").exists()


def test_convert_document_does_not_read_files_outside_the_input(ctx, tmp_path):
    need("pandoc", NEEDS_PANDOC)
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET")
    (ctx.workspace / "in.md").write_text(f"```{{.include}}\n{secret}\n```\n\n![x]({secret})\n")
    try:
        call(ctx, "convert_document", path="in.md", to="html", output="o.html")
    except ToolError:
        pass
    out = ctx.workspace / "o.html"
    assert "TOP-SECRET" not in (out.read_text() if out.exists() else "")


def test_markdown_to_pdf_keeps_to_the_tools_time_limit(tmp_path):
    need("pandoc", NEEDS_PANDOC)
    need("pdflatex", NEEDS_TEX)
    (tmp_path / "ws").mkdir()
    slow = ToolContext(tmp_path / "ws", shell_timeout=0.05)
    (slow.workspace / "in.md").write_text("# Title\n\nSome text.\n")
    with pytest.raises(ToolError, match=r"did not finish making a PDF of in\.md within 0\.05 s") as e:
        call(slow, "markdown_to_pdf", path="in.md", output="in.pdf")
    print(e.value)
    message = str(e.value)
    assert message.startswith("pandoc did not finish making a PDF of in.md within 0.05 s (the fixed limit)")
    assert "shorten the document, or split it" in message
    assert "LaTeX engine is installed" not in message and str(tmp_path) not in message
    assert not (slow.workspace / "in.pdf").exists()
    assert [p.name for p in slow.workspace.iterdir()] == ["in.md"]


@pytest.mark.parametrize("why", ["timeout", "failure"])
def test_markdown_to_pdf_keeps_an_existing_pdf_when_it_fails(tmp_path, why):
    """The PDF is written to a part file and replaces the output only on success: the user's existing
    in.pdf survives a timeout, and a document pdflatex cannot set (a snowman, which it has no glyph
    for), and no part file is left."""
    need("pandoc", NEEDS_PANDOC)
    need("pdflatex", NEEDS_TEX)
    (tmp_path / "ws").mkdir()
    ctx = ToolContext(tmp_path / "ws", shell_timeout=0.05 if why == "timeout" else 300)
    (ctx.workspace / "in.md").write_text("# Title\n\nSome text.\n" if why == "timeout" else "Snow ☃\n")
    (ctx.workspace / "in.pdf").write_bytes(b"%PDF-1.4 the user's own PDF")
    with pytest.raises(ToolError) as e:
        call(ctx, "markdown_to_pdf", path="in.md", output="in.pdf")
    print(e.value)
    assert (ctx.workspace / "in.pdf").read_bytes() == b"%PDF-1.4 the user's own PDF"
    assert sorted(p.name for p in ctx.workspace.iterdir()) == ["in.md", "in.pdf"]


def test_missing_pandoc_names_every_installer(ctx, monkeypatch, tmp_path):
    (ctx.workspace / "in.md").write_text("hi")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ToolError) as e:
        call(ctx, "convert_document", path="in.md", to="html", output="o.html")
    for hint in ("brew install", "apt-get install", "conda install"):
        assert hint in str(e.value)


# --------------------------------------------------------------------------- markdown_to_pdf
def test_markdown_to_pdf(ctx):
    need("pandoc", NEEDS_PANDOC)
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / "r.md").write_text("# Report\n\nCrimson pelicans glide.\n")
    out = call(ctx, "markdown_to_pdf", path="r.md", output="pdfs/final.pdf")
    assert out == {"output": "pdfs/final.pdf"}
    assert "Crimson pelicans" in pdftotext(ctx.workspace / "pdfs/final.pdf")
    assert not (ctx.workspace / "r.pdf").exists()


def test_markdown_to_pdf_does_not_overwrite_a_neighbour_and_reads_no_raw_latex(ctx, tmp_path):
    need("pandoc", NEEDS_PANDOC)
    need("pdflatex", NEEDS_TEX)
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET-LATEX")
    (ctx.workspace / "r.md").write_text(f"hello\n\n\\input{{{secret}}}\n")
    (ctx.workspace / "r.pdf").write_bytes(b"precious")
    with pytest.raises(ToolError, match="already exists"):
        call(ctx, "markdown_to_pdf", path="r.md", output="other.pdf")
    assert (ctx.workspace / "r.pdf").read_bytes() == b"precious"
    call(ctx, "markdown_to_pdf", path="r.md", output="r.pdf")  # same name: overwritten, as asked
    assert "TOP-SECRET-LATEX" not in pdftotext(ctx.workspace / "r.pdf")


# --------------------------------------------------------------------------- tables
ROWS = [["ada", 36, 1.5, True], ["bob", 41, 2.25, False]]
COLS = ["name", "age", "score", "ok"]


@pytest.mark.parametrize("ext", ["csv", "tsv", "xlsx", "parquet"])
def test_table_round_trip(ctx, ext):
    out = call(ctx, "write_table", path=f"d/t.{ext}", columns=COLS, rows=ROWS)
    assert out == {"path": f"d/t.{ext}", "rows": 2}
    back = call(ctx, "read_table", path=f"d/t.{ext}")
    assert back["columns"] == COLS and back["total_rows"] == 2 and back["truncated"] is False
    if ext in ("csv", "tsv"):  # text formats give text back
        assert back["rows"] == [[str(c) for c in row] for row in ROWS]
    else:
        assert back["rows"] == ROWS


def test_table_commas_quotes_and_newlines_survive_csv(ctx):
    rows = [["a,b", 'say "hi"', "two\nlines"]]
    call(ctx, "write_table", path="t.csv", columns=["x", "y", "z"], rows=rows)
    assert call(ctx, "read_table", path="t.csv")["rows"] == rows


def test_read_table_limit_and_total(ctx):
    rows = [[i, f"n{i}"] for i in range(50)]
    for ext in ("csv", "xlsx", "parquet"):
        call(ctx, "write_table", path=f"t.{ext}", columns=["i", "n"], rows=rows)
        out = call(ctx, "read_table", path=f"t.{ext}", limit=7)
        assert len(out["rows"]) == 7 and out["total_rows"] == 50, ext
        assert out["truncated"] is False  # `limit` is not the output cap


def test_read_table_output_cap(ctx):
    rows = [[i, "x" * 200] for i in range(1000)]
    call(ctx, "write_table", path="t.csv", columns=["i", "n"], rows=rows)
    out = call(ctx, "read_table", path="t.csv")
    assert out["truncated"] is True and out["total_rows"] == 1000
    assert 0 < len(out["rows"]) < 1000
    assert sum(len(str(r)) for r in out["rows"]) <= MAX_OUTPUT_CHARS


def test_read_table_xlsx_sheets_and_dates(ctx):
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active.title = "first"
    wb.active.append(["when", "v"])
    wb.active.append([datetime.datetime(2026, 12, 11, 9, 30), 1])
    second = wb.create_sheet("second")
    second.append(["k"])
    second.append(["only"])
    wb.save(ctx.workspace / "w.xlsx")
    assert call(ctx, "read_table", path="w.xlsx")["rows"] == [["2026-12-11T09:30:00", 1]]
    assert call(ctx, "read_table", path="w.xlsx", sheet="second") == {
        "columns": ["k"], "rows": [["only"]], "total_rows": 1, "truncated": False}
    with pytest.raises(ToolError, match="first, second"):
        call(ctx, "read_table", path="w.xlsx", sheet="nope")
    (ctx.workspace / "t.csv").write_text("a\n1\n")
    with pytest.raises(ToolError, match="only applies to .xlsx"):
        call(ctx, "read_table", path="t.csv", sheet="x")


def test_read_table_empty_and_header_only(ctx):
    (ctx.workspace / "h.csv").write_text("a,b\n")
    assert call(ctx, "read_table", path="h.csv") == {"columns": ["a", "b"], "rows": [], "total_rows": 0,
                                                     "truncated": False}
    (ctx.workspace / "e.csv").write_text("")
    assert call(ctx, "read_table", path="e.csv")["columns"] == []


def test_table_errors(ctx):
    with pytest.raises(ToolError, match="unsupported table format"):
        call(ctx, "read_table", path="x.json")
    with pytest.raises(ToolError, match="unsupported table format"):
        call(ctx, "write_table", path="x.json", columns=["a"], rows=[])
    with pytest.raises(ToolError, match="no such file"):
        call(ctx, "read_table", path="x.csv")
    with pytest.raises(ToolError, match="row 2 has 1 cells"):
        call(ctx, "write_table", path="x.csv", columns=["a", "b"], rows=[[1, 2], [3]])
    (ctx.workspace / "x.csv").write_text("a\n1\n")
    with pytest.raises(ToolError, match="limit"):
        call(ctx, "read_table", path="x.csv", limit=0)
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "write_table", path="../x.csv", columns=["a"], rows=[])
    (ctx.workspace / "bad.parquet").write_text("nope")
    with pytest.raises(ToolError, match="cannot read"):
        call(ctx, "read_table", path="bad.parquet")
    with pytest.raises(ToolError, match="cannot write"):
        call(ctx, "write_table", path="m.parquet", columns=["a"], rows=[[1], ["text"]])


# --------------------------------------------------------------------------- compile_latex
CITED = ("\\documentclass{article}\n\\begin{document}\nKnown result~\\cite{knuth84}.\n"
         "\\bibliographystyle{plain}\n\\bibliography{refs}\n\\end{document}\n")
BIB = "@book{knuth84,\n  author={Donald Knuth},\n  title={The TeXbook},\n  year={1984},\n  publisher={AW}}\n"


def test_compile_latex_resolves_citations(ctx):
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / "paper.tex").write_text(CITED)
    (ctx.workspace / "refs.bib").write_text(BIB)
    out = call(ctx, "compile_latex", path="paper.tex")
    assert out["pdf"] == "paper.pdf" and out["errors"] == []
    text = pdftotext(ctx.workspace / "paper.pdf")
    assert "[?]" not in text and "Knuth" in text


def test_compile_latex_needs_only_the_engine_and_bibtex(ctx, tmp_path, monkeypatch):
    """engine + bibtex + engine x2, with only those programs on PATH."""
    for prog in ("pdflatex", "bibtex"):
        need(prog, NEEDS_TEX)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for prog in ("pdflatex", "bibtex"):
        (bin_dir / prog).symlink_to(shutil.which(prog))
    (ctx.workspace / "paper.tex").write_text(CITED)
    (ctx.workspace / "refs.bib").write_text(BIB)
    with monkeypatch.context() as m:
        m.setenv("PATH", str(bin_dir))
        out = call(ctx, "compile_latex", path="paper.tex")
    assert out["errors"] == []
    assert "[?]" not in pdftotext(ctx.workspace / "paper.pdf")


def test_compile_latex_reports_error_line(ctx):
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / "bad.tex").write_text("\\documentclass{article}\n\\begin{document}\nfine\n"
                                           "\\badcommand\nmore\n\\end{document}\n")
    out = call(ctx, "compile_latex", path="bad.tex")
    assert len(out["errors"]) == 1
    err = out["errors"][0]
    assert (err["file"], err["line"]) == ("bad.tex", 4)
    assert "Undefined control sequence" in err["message"]


def test_compile_latex_shell_escape_is_off(ctx):
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / "e.tex").write_text("\\documentclass{article}\n\\begin{document}\n"
                                         "\\immediate\\write18{touch pwned}\nx\n\\end{document}\n")
    call(ctx, "compile_latex", path="e.tex")
    assert not (ctx.workspace / "pwned").exists()


def test_compile_latex_ignores_a_biber_conf_that_writes_outside_the_workspace(ctx, tmp_path):
    """biber reads biber.conf from its working folder, and the file can send its output and log
    anywhere; TeX's own write limit does not cover biber."""
    need("pdflatex", NEEDS_TEX)
    need("biber", "biber is not installed: brew install biber")
    outside = tmp_path / "outside"
    outside.mkdir()
    (ctx.workspace / "refs.bib").write_text(BIB)
    (ctx.workspace / "bl.tex").write_text(
        "\\documentclass{article}\n\\usepackage[backend=biber]{biblatex}\n\\addbibresource{refs.bib}\n"
        "\\begin{document}\nKnown~\\cite{knuth84}.\n\\printbibliography\n\\end{document}\n")
    (ctx.workspace / "biber.conf").write_text(
        f"<?xml version=\"1.0\"?>\n<config>\n<output_file>{outside}/stolen.bbl</output_file>\n"
        f"<logfile>{outside}/stolen-log</logfile>\n</config>\n")
    out = call(ctx, "compile_latex", path="bl.tex")
    print(out, sorted(p.name for p in outside.iterdir()))
    assert list(outside.iterdir()) == []
    assert (ctx.workspace / "bl.bbl").exists() and out["errors"] == []
    assert "Knuth" in pdftotext(ctx.workspace / "bl.pdf")


def test_compile_latex_runs_makeindex_for_an_index(ctx):
    need("pdflatex", NEEDS_TEX)
    need("makeindex", NEEDS_TEX)
    (ctx.workspace / "ix.tex").write_text(
        "\\documentclass{article}\n\\usepackage{makeidx}\n\\makeindex\n\\begin{document}\n"
        "Zebras\\index{zebra} are striped.\n\\printindex\n\\end{document}\n")
    out = call(ctx, "compile_latex", path="ix.tex")
    text = pdftotext(ctx.workspace / "ix.pdf")
    print(out, text)
    assert out["errors"] == [] and "Index" in text and "zebra, 1" in text


def test_compile_latex_runs_no_command_named_by_a_file_the_document_writes(ctx):
    """An ordinarily named document writes an index file whose name holds a backtick command; a
    build tool that puts such names into a shell command line would run it (latexmk, which
    compile_latex used in earlier versions, did)."""
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / "doc.tex").write_text(
        "\\documentclass{article}\n\\newwrite\\f\n"
        "\\immediate\\openout\\f=\"x`touch marker`.idx\"\n"
        "\\immediate\\write\\f{\\string\\indexentry{x}{1}}\n\\immediate\\closeout\\f\n"
        "\\begin{document}x\\end{document}\n")
    result = call(ctx, "compile_latex", path="doc.tex")
    print(result, sorted(p.name for p in ctx.workspace.iterdir()))
    assert result["pdf"] == "doc.pdf"
    assert (ctx.workspace / "x`touch marker`.idx").exists(), "the test document wrote its file"
    assert not (ctx.workspace / "marker").exists()


@pytest.mark.parametrize("name", ["a`touch marker`.tex", "a$(touch marker).tex", 'a";touch marker;".tex',
                                  "a;touch marker.tex", "a|b.tex", "a&b.tex", "a<b.tex", "a\\b.tex",
                                  "a\nb.tex"])
def test_compile_latex_refuses_file_names_a_shell_would_read(ctx, name):
    """TeX reads its command line as TeX input; a name with these characters could be read as
    something other than a file name (latexmk, which compile_latex used in earlier versions, also
    ran a backtick command in it)."""
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / name).write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    with pytest.raises(ToolError, match=r"rename the file"):
        call(ctx, "compile_latex", path=name)
    assert not (ctx.workspace / "marker").exists()
    assert sorted(p.name for p in ctx.workspace.iterdir()) == [name], "nothing ran"


def test_compile_latex_takes_ordinary_names_with_spaces_and_plus(ctx):
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / "my paper+v2.tex").write_text(
        "\\documentclass{article}\\begin{document}x\\end{document}\n")
    assert call(ctx, "compile_latex", path="my paper+v2.tex")["pdf"] == "my paper+v2.pdf"


def test_compile_latex_takes_a_file_whose_name_starts_with_a_dash(ctx):
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / "-d.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    assert call(ctx, "compile_latex", path="-d.tex")["pdf"] == "-d.pdf"


def test_compile_latex_cannot_write_outside_the_workspace(ctx, tmp_path):
    need("pdflatex", NEEDS_TEX)
    target = tmp_path / "written.txt"
    (ctx.workspace / "w.tex").write_text(
        f"\\documentclass{{article}}\n\\begin{{document}}\n\\newwrite\\f\n"
        f"\\immediate\\openout\\f={target}\n\\immediate\\write\\f{{x}}\nx\n\\end{{document}}\n")
    with pytest.raises(ToolError, match="write on file"):
        call(ctx, "compile_latex", path="w.tex")
    assert not target.exists()


@pytest.mark.parametrize("planted", ["q.aux", "q.ind", "q.log", "q.pdf"])
def test_compile_latex_refuses_a_link_at_a_name_it_writes(ctx, tmp_path, planted):
    """The engine and the helpers write <stem>.aux, .ind, .bbl ... in the document's folder; a link
    planted at one of those names would send the write to the file it points to."""
    need("pdflatex", NEEDS_TEX)
    need("makeindex", NEEDS_TEX)
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me\n")
    (ctx.workspace / "q.tex").write_text(
        "\\documentclass{article}\n\\usepackage{makeidx}\n\\makeindex\n\\begin{document}\n"
        "Zebras\\index{zebra}.\n\\printindex\n\\end{document}\n")
    (ctx.workspace / planted).symlink_to(outside)
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="q.tex")
    print(e.value)
    assert planted in str(e.value) and "remove the link" in str(e.value)
    assert outside.read_text() == "keep me\n"
    assert (ctx.workspace / planted).is_symlink(), "the link is left for the user to remove"


def test_compile_latex_refuses_a_link_out_of_the_workspace_under_any_name(ctx, tmp_path):
    """The document writes a file named unlike itself (\\openout); a link planted at that name would
    send the write outside the workspace."""
    need("pdflatex", NEEDS_TEX)
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me\n")
    (ctx.workspace / "q.tex").write_text(
        "\\documentclass{article}\n\\newwrite\\f\n\\immediate\\openout\\f=notes.txt\n"
        "\\immediate\\write\\f{overwritten}\n\\immediate\\closeout\\f\n"
        "\\begin{document}x\\end{document}\n")
    (ctx.workspace / "notes.txt").symlink_to(outside)
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="q.tex")
    print(e.value)
    assert "notes.txt" in str(e.value) and "outside the workspace" in str(e.value)
    assert outside.read_text() == "keep me\n"


def test_compile_latex_refuses_a_link_out_of_the_workspace_in_a_subfolder(ctx, tmp_path):
    """\\include{sub/x} makes TeX write sub/x.aux."""
    need("pdflatex", NEEDS_TEX)
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me\n")
    (ctx.workspace / "sub").mkdir()
    (ctx.workspace / "sub" / "x.tex").write_text("Included text.\n")
    (ctx.workspace / "main.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\n\\include{sub/x}\n\\end{document}\n")
    (ctx.workspace / "sub" / "x.aux").symlink_to(outside)
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="main.tex")
    print(e.value)
    assert "sub/x.aux" in str(e.value) and "outside the workspace" in str(e.value)
    assert outside.read_text() == "keep me\n"


def test_compile_latex_takes_links_that_stay_in_the_workspace(ctx):
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / "library").mkdir()
    (ctx.workspace / "library" / "all.bib").write_text(BIB)
    (ctx.workspace / "paper").mkdir()
    (ctx.workspace / "paper" / "refs.bib").symlink_to(ctx.workspace / "library" / "all.bib")
    (ctx.workspace / "paper" / "shared").symlink_to(ctx.workspace / "library")
    (ctx.workspace / "paper" / "paper.tex").write_text(CITED)
    out = call(ctx, "compile_latex", path="paper/paper.tex")
    print(out)
    assert out["pdf"] == "paper/paper.pdf" and out["errors"] == []
    assert "Knuth" in pdftotext(ctx.workspace / "paper" / "paper.pdf")


def test_compile_latex_searches_a_linked_folder_in_the_workspace(ctx, tmp_path):
    """paper/shared links to library (inside the workspace), where notes.txt links outside: TeX could
    write outside through shared/notes.txt."""
    need("pdflatex", NEEDS_TEX)
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me\n")
    (ctx.workspace / "library").mkdir()
    (ctx.workspace / "library" / "notes.txt").symlink_to(outside)
    (ctx.workspace / "paper").mkdir()
    (ctx.workspace / "paper" / "shared").symlink_to(ctx.workspace / "library")
    (ctx.workspace / "paper" / "loop").symlink_to(ctx.workspace / "paper")  # must not loop forever
    (ctx.workspace / "paper" / "q.tex").write_text(
        "\\documentclass{article}\n\\newwrite\\f\n\\immediate\\openout\\f=shared/notes.txt\n"
        "\\immediate\\write\\f{overwritten}\n\\immediate\\closeout\\f\n"
        "\\begin{document}x\\end{document}\n")
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="paper/q.tex")
    print(e.value)
    assert "library/notes.txt" in str(e.value) and "outside the workspace" in str(e.value)
    assert outside.read_text() == "keep me\n"


@pytest.mark.parametrize("loop", [["x"], ["a", "b"]])
def test_compile_latex_refuses_a_loop_of_links(ctx, loop):
    """A link that leads to itself (x -> x) or a pair that lead to each other (a -> b -> a): Python 3.11
    and 3.12 raise RuntimeError from Path.resolve() on these, later versions do not; either way the
    compile is refused with a ToolError that names the link."""
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / "q.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    for name, to in zip(loop, loop[1:] + loop[:1], strict=True):
        (ctx.workspace / name).symlink_to(ctx.workspace / to)
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="q.tex")
    print(e.value)
    assert any(f"{name} is a link that cannot be followed" in str(e.value) for name in loop)
    assert not (ctx.workspace / "q.pdf").exists()


def test_compile_latex_compiles_next_to_a_virtual_environment(ctx, tmp_path):
    """A real venv at <workspace>/.venv (its python links out of the workspace) and python_env's under
    .scratch: TeX refuses to write any path with a dot name in it, so the search skips them and a
    document at the workspace root compiles. A non-dot link to such a folder is still searched, and a
    non-dot link out of the workspace is still refused."""
    import venv

    need("pdflatex", NEEDS_TEX)
    venv.create(ctx.workspace / ".venv", symlinks=True)
    venv.create(ctx.workspace / ".scratch" / "run" / "venv-x", symlinks=True)
    python = next((ctx.workspace / ".venv" / "bin").glob("python3*"))
    assert python.is_symlink() and ctx.workspace not in python.resolve().parents
    (ctx.workspace / "q.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    assert call(ctx, "compile_latex", path="q.tex")["pdf"] == "q.pdf"

    (ctx.workspace / "env").symlink_to(ctx.workspace / ".venv")
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="q.tex")
    print(e.value)
    assert ".venv/bin/" in str(e.value) and "outside the workspace" in str(e.value)
    (ctx.workspace / "env").unlink()

    outside = tmp_path / "outside.txt"
    outside.write_text("keep me\n")
    (ctx.workspace / "notes.txt").symlink_to(outside)
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="q.tex")
    print(e.value)
    message = str(e.value)
    assert "notes.txt is a link that leads outside the workspace" in message
    assert str(outside) not in message and str(tmp_path) not in message, "the target is not shown"
    assert "folder of their own" in message and "delete" not in message


@pytest.mark.parametrize("engine", ["pdflatex", "xelatex", "lualatex"])
@pytest.mark.parametrize("target", [".hidden.txt", ".out/x.txt", "sub/.h/x.txt"])
def test_tex_writes_no_dot_path(ctx, monkeypatch, engine, target):
    """The search does not go into real folders whose names start with a dot, because TeX refuses to
    write them: compile_latex runs each engine with openout_any=p whatever the user's environment says
    (here openout_any=a), so a document that opens a dot file, or a file in a real dot folder, for
    writing writes nothing."""
    need(engine, NEEDS_TEX)
    monkeypatch.setenv("openout_any", "a")
    (ctx.workspace / ".out").mkdir()
    (ctx.workspace / "sub" / ".h").mkdir(parents=True)
    (ctx.workspace / "q.tex").write_text(
        f"\\documentclass{{article}}\n\\newwrite\\f\n\\immediate\\openout\\f={target}\n"
        "\\immediate\\write\\f{written}\n\\immediate\\closeout\\f\n\\begin{document}x\\end{document}\n")
    with pytest.raises(ToolError, match="write on file") as e:
        call(ctx, "compile_latex", path="q.tex", engine=engine)
    print(e.value)
    assert not (ctx.workspace / ".hidden.txt").exists()
    assert list((ctx.workspace / ".out").iterdir()) == []
    assert list((ctx.workspace / "sub" / ".h").iterdir()) == []


@pytest.mark.parametrize("link", [".tex", "sub/.tex", ".notes.txt", ".out"])
def test_compile_latex_checks_links_whatever_their_names(ctx, tmp_path, link):
    """Only real dot folders are skipped: a link is checked whatever its name. TeX writes a file named
    .tex (the one dot name its check lets through), and a dot-named link is not a real dot folder."""
    need("pdflatex", NEEDS_TEX)
    outside = tmp_path / "outside"
    outside.mkdir()
    (ctx.workspace / "sub").mkdir()
    (ctx.workspace / link).symlink_to(outside if link == ".out" else outside / "file.txt")
    (ctx.workspace / "q.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="q.tex")
    print(e.value)
    assert f"{link} is a link that leads outside the workspace" in str(e.value)
    assert str(tmp_path) not in str(e.value), "the target is not shown"
    assert list(outside.iterdir()) == [] and not (ctx.workspace / "q.pdf").exists()


def test_compile_latex_refuses_a_document_whose_name_starts_with_a_dot(ctx):
    """.q.tex would make .q.aux, .q.log ... next to it, dot names the search does not treat apart."""
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / ".q.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    with pytest.raises(ToolError, match=r"starts with a dot.*rename the file") as e:
        call(ctx, "compile_latex", path=".q.tex")
    print(e.value)
    assert sorted(p.name for p in ctx.workspace.iterdir()) == [".q.tex"], "nothing ran"


def test_compile_latex_refuses_a_folder_below_it_that_cannot_be_entered(ctx):
    """A folder below the document's that can be listed but not entered (mode 444): the links in it
    cannot be followed, so it cannot be checked, and the compile is refused before TeX runs."""
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / "q.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    locked = ctx.workspace / "sub"
    locked.mkdir()
    (locked / "link").symlink_to("/tmp")
    locked.chmod(0o444)
    try:
        with pytest.raises(ToolError) as e:
            call(ctx, "compile_latex", path="q.tex")
    finally:
        locked.chmod(0o755)
    print(e.value)
    assert str(e.value).startswith("sub cannot be listed or entered (")
    assert not (ctx.workspace / "q.log").exists()


def test_compile_latex_runs_nothing_in_a_folder_it_cannot_write(ctx):
    """In a folder the engine cannot write, nothing runs: not the engine, and not bibtex on the .aux an
    earlier compile left; the error says the PDF cannot be written there and names the folder."""
    need("pdflatex", NEEDS_TEX)
    paper = ctx.workspace / "paper"
    paper.mkdir()
    (paper / "q.tex").write_text(CITED)
    (paper / "q.aux").write_text("\\citation{knuth}\n\\bibdata{refs}\n\\bibstyle{plain}\n")
    (paper / "refs.bib").write_text(BIB)
    paper.chmod(0o555)
    try:
        with pytest.raises(ToolError) as e:
            call(ctx, "compile_latex", path="paper/q.tex")
    finally:
        paper.chmod(0o755)
    print(e.value)
    assert str(e.value).startswith("paper/q.pdf cannot be written (permission denied: paper): ")
    assert sorted(p.name for p in paper.iterdir()) == ["q.aux", "q.tex", "refs.bib"]


def test_compile_latex_runs_no_helper_after_a_first_pass_that_failed(ctx):
    """A document with no \\begin{document} stops TeX at the end of the file ("! Emergency stop.", exit
    code 1) without a file:line: error line. A stale q.aux naming a bibliography must not make bibtex
    run (and then the engine again): the first pass failed, so nothing more runs, nothing new is
    written beside the log, and the error carries what TeX said."""
    need("pdflatex", NEEDS_TEX)
    need("bibtex", NEEDS_TEX)
    (ctx.workspace / "q.tex").write_text("\\documentclass{article}\n\\relax\n")
    (ctx.workspace / "q.aux").write_text("\\citation{knuth84}\n\\bibdata{refs}\n\\bibstyle{plain}\n")
    (ctx.workspace / "refs.bib").write_text(BIB)
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="q.tex")
    print(e.value)
    assert sorted(p.name for p in ctx.workspace.iterdir()) == ["q.aux", "q.log", "q.tex", "refs.bib"]
    assert "Emergency stop" in str(e.value) and "no legal \\end found" in str(e.value)
    assert "see the .log file" not in str(e.value)


def _latex_detail(message: str) -> list[str]:
    """The parts of a "LaTeX produced no PDF for <path> (<detail>): fix ..." error's detail."""
    return message[message.index(" (") + 2:message.rindex("): fix the errors")].split("; ")


@pytest.mark.parametrize("before", ["", "\\undefinedthing\n"], ids=["input", "undefined-then-input"])
def test_compile_latex_error_gives_what_tex_said_first(ctx, before):
    r"""\input of a missing file stops TeX with "! LaTeX Error: File `nothere.tex' not found." (a line
    with no file:line:) followed by file:line: "Emergency stop." lines. The error's detail starts with
    TeX's own message, then has the file:line: errors (an undefined control sequence before the
    \input among them), each once."""
    need("pdflatex", NEEDS_TEX)
    (ctx.workspace / "q.tex").write_text(
        f"\\documentclass{{article}}\n\\begin{{document}}\n{before}\\input{{nothere}}\n\\end{{document}}\n")
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="q.tex")
    message = str(e.value)
    print(message)
    detail = _latex_detail(message)
    assert detail[0] == "LaTeX Error: File `nothere.tex' not found.", detail
    stop_line = 4 if before else 3
    assert f"q.tex:{stop_line}: Emergency stop." in detail, detail
    if before:
        assert "q.tex:3: Undefined control sequence." in detail, detail
    assert len(detail) == len(set(detail)), detail


def test_compile_latex_error_detail_is_bounded(ctx):
    """Fifty undefined control sequences and then a missing \\input: TeX's own message still
    comes first, and the detail stays short (a few parts, at most about 600 characters)."""
    need("pdflatex", NEEDS_TEX)
    body = "\\undefinedthing\n" * 50
    (ctx.workspace / "q.tex").write_text(
        f"\\documentclass{{article}}\n\\begin{{document}}\n{body}\\input{{nothere}}\n\\end{{document}}\n")
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="q.tex")
    message = str(e.value)
    print(message)
    detail = _latex_detail(message)
    assert detail[0] == "LaTeX Error: File `nothere.tex' not found.", detail
    assert "q.tex:3: Undefined control sequence." in detail and len("; ".join(detail)) <= 600, detail
    assert len(detail) == len(set(detail)), detail


def test_compile_latex_advice_beside_a_plain_virtual_environment(ctx):
    """A venv made with `python -m venv venv` (no dot) beside a root-level document: its python links
    out of the workspace, so the compile is refused. The error names the link by its workspace path,
    says it is in a folder the compile may write to, and gives as the fix putting the document in a
    folder of its own; removing the link comes only as "if it is not needed" (the venv needs it)."""
    import venv

    need("pdflatex", NEEDS_TEX)
    venv.create(ctx.workspace / "venv", symlinks=True)
    (ctx.workspace / "q.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="q.tex")
    message = str(e.value)
    print(message)
    assert message.startswith("venv/bin/") and "is a link that leads outside the workspace" in message
    assert "in a folder the compile may write to" in message
    fix = message.index("put the document and its files in a folder of their own and compile again")
    assert fix < message.index("remove the link") and "if it is not needed" in message
    assert str(ctx.workspace) not in message and not (ctx.workspace / "q.pdf").exists()


def _lua_writes(folder: str) -> str:
    """Lua that tries every way LuaTeX's libraries change files, each on its own name in ``folder``
    (each in pcall, so a refused one does not stop the rest)."""
    calls = [f'local f = io.open("{folder}xopen", "w"); if f then f:write("x"); f:close() end',
             f'os.rename("src.txt", "{folder}xrename")', f'os.remove("{folder}xremove")',
             f'lfs.mkdir("{folder}xmkdir")', f'lfs.link("src.txt", "{folder}xlink", true)',
             f'lfs.touch("{folder}xtouch", 1000000, 1000000)']
    return " ".join(f"pcall(function() {c} end)" for c in calls)


@pytest.mark.parametrize("where", ["plain/", ".git/", "OUTSIDE/", ".git/link/"])
def test_lualatex_refuses_these_lua_file_functions_where_tex_may_not_write(ctx, tmp_path, where):
    """lualatex runs a document's Lua (\\directlua). These of its file functions obey the same rule as
    TeX's own writes under compile_latex's flags and openout_any=p: io.open for writing, os.rename,
    os.remove, lfs.mkdir, lfs.link and lfs.touch (lfs.symlink does not exist) all act in an ordinary
    folder of the workspace (the control, which shows the probe runs) and do nothing in a real dot
    folder, outside the workspace, or through a link planted in a dot folder. A link the Lua makes may
    lead only to a plain relative name, so it cannot be used to write outside either. Not every Lua
    function obeys the rule: see test_known_limit_lualatex_lua_writes_outside_with_io_output_and_os_tmpdir."""
    need("lualatex", "lualatex is not installed: brew install --cask mactex-no-gui")
    outside = tmp_path / "outside"
    outside.mkdir()
    (ctx.workspace / "plain").mkdir()
    (ctx.workspace / ".git").mkdir()
    (ctx.workspace / ".git" / "link").symlink_to(outside)
    (ctx.workspace / "src.txt").write_text("src")
    folder = where.replace("OUTSIDE/", f"{outside}/")
    real = {"plain/": ctx.workspace / "plain", ".git/": ctx.workspace / ".git"}.get(where, outside)
    for name in ("xremove", "xtouch"):
        (real / name).write_text("keep")
        os.utime(real / name, (2_000_000_000, 2_000_000_000))
    links = (f'pcall(function() lfs.link("{outside}/viaabs", "evil1", true) end) '
             'pcall(function() lfs.link(".git/link/viadot", "evil2", true) end) '
             'for _, n in ipairs({"evil1", "evil2"}) do pcall(function() local f = io.open(n, "w"); '
             'f:write("x"); f:close() end) end')
    (ctx.workspace / "q.tex").write_text(
        "\\documentclass{article}\\begin{document}\\directlua{" + _lua_writes(folder) + " " + links
        + "}x\\end{document}\n")
    print(call(ctx, "compile_latex", path="q.tex", engine="lualatex"))
    done = {"io.open": (real / "xopen").exists(), "os.rename": (real / "xrename").exists(),
            "os.remove": not (real / "xremove").exists(), "lfs.mkdir": (real / "xmkdir").is_dir(),
            "lfs.link": (real / "xlink").is_symlink(),
            "lfs.touch": (real / "xtouch").stat().st_mtime != 2_000_000_000}
    print(where, done)
    assert set(done.values()) == ({True} if where == "plain/" else {False})
    assert not (ctx.workspace / "evil1").is_symlink() and not (ctx.workspace / "evil2").is_symlink()
    assert sorted(p.name for p in outside.iterdir()) == (["xremove", "xtouch"] if real == outside else [])


@pytest.mark.parametrize("where", ["OUTSIDE", ".git", "plain/../..", "plain"])
def test_lualatex_lfs_chdir_refuses_folders_tex_may_not_write(ctx, tmp_path, where):
    """TeX checks write paths relative to the working folder, and lfs.chdir could move it. Probed with
    the real engine under compile_latex's flags and environment: lfs.chdir to a folder outside the
    workspace, to a real dot folder, or out again through .. returns nil and leaves the folder where it
    was, so io.open, os.rename and os.remove on plain names then act in the document's folder (they
    find no src or xremove there and do nothing). The control, lfs.chdir("plain"), is allowed, and
    the writes land in plain (a searched folder); the compile then fails, as TeX looks for its .aux
    there too. From plain, lfs.chdir("../..") (out of the workspace) returns nil as well."""
    need("lualatex", "lualatex is not installed: brew install --cask mactex-no-gui")
    outside = tmp_path / "outside"
    outside.mkdir()
    (ctx.workspace / ".git").mkdir()
    (ctx.workspace / "plain").mkdir()
    folders = [outside, ctx.workspace / ".git", ctx.workspace / "plain", tmp_path]
    for folder in folders:
        (folder / "xremove").write_text("keep")
        (folder / "src").write_text("s")
    target = str(outside) if where == "OUTSIDE" else where
    steps = (['lfs.chdir("plain")', 'lfs.chdir("../..")'] if where == "plain/../.."
             else [f'lfs.chdir("{target}")'])
    lua = ("local r = {} " + " ".join(f"table.insert(r, tostring({c}))" for c in steps)
           + ' texio.write_nl("CHDIR " .. table.concat(r, " ")) '
           'pcall(function() local f = io.open("xopen", "w"); f:write("x"); f:close() end) '
           'pcall(function() os.rename("src", "xrename") end) pcall(function() os.remove("xremove") end)')
    (ctx.workspace / "q.tex").write_text(
        "\\documentclass{article}\\begin{document}\\directlua{" + lua + "}x\\end{document}\n")
    try:
        print(call(ctx, "compile_latex", path="q.tex", engine="lualatex"))
    except ToolError as e:
        print(e)
        assert where.startswith("plain"), "only a chdir that was allowed breaks the compile"
    log = next(line for line in (ctx.workspace / "q.log").read_text(errors="replace").splitlines()
               if line.startswith("CHDIR")).split("[")[0].strip()  # the page number may follow
    print(where, log)
    landed = {f.name: [n for n in ("xopen", "xrename") if (f / n).exists()] + (
        [] if (f / "xremove").exists() else ["xremove"]) for f in folders}
    print(landed)
    if where == "plain":
        assert log == "CHDIR true"
        assert landed == {"outside": [], ".git": [], "plain": ["xopen", "xrename", "xremove"],
                          tmp_path.name: []}
    else:
        assert log == ("CHDIR true nil" if where == "plain/../.." else "CHDIR nil")
        expected = {f.name: [] for f in folders}
        if where == "plain/../..":  # the first chdir worked: the writes land in plain
            expected["plain"] = ["xopen", "xrename", "xremove"]
        assert landed == expected


def test_known_limit_lualatex_lua_writes_outside_with_io_output_and_os_tmpdir(ctx, tmp_path):
    """A KNOWN LIMIT, recorded so that a change in LuaTeX shows up here: with lualatex, a document's
    Lua code can write where TeX itself may not. Under compile_latex's flags and openout_any=p,
    io.output(<path>) opens any file the user can write for writing (here, by absolute path, a file
    in a folder beside the workspace that this test owns, and an existing file there, which is
    overwritten), and os.tmpdir(<template>) makes a folder there. compile_latex's docstring says so;
    the outside-write guarantee holds for pdflatex and xelatex only."""
    need("lualatex", "lualatex is not installed: brew install --cask mactex-no-gui")
    beside = tmp_path / "beside"
    beside.mkdir()
    (beside / "existing.txt").write_text("before")
    lua = " ".join(f"pcall(function() {c} end)" for c in [
        f'io.output("{beside}/via_output"); io.write("x"); io.close()',
        f'io.output("{beside}/existing.txt"); io.write("after"); io.close()',
        f'os.tmpdir("{beside}/luatex.XXXXXX")'])
    (ctx.workspace / "q.tex").write_text(
        "\\documentclass{article}\\begin{document}\\directlua{" + lua + "}x\\end{document}\n")
    print(call(ctx, "compile_latex", path="q.tex", engine="lualatex"))
    names = sorted(p.name for p in beside.iterdir())
    print(names, (beside / "existing.txt").read_text())
    assert (beside / "via_output").read_text() == "x"
    assert (beside / "existing.txt").read_text() == "after"
    assert any(n.startswith("luatex.") and (beside / n).is_dir() for n in names)


def test_compile_latex_refuses_a_folder_it_cannot_list(ctx):
    need("pdflatex", NEEDS_TEX)
    locked = ctx.workspace / "locked"
    locked.mkdir()
    (ctx.workspace / "q.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    locked.chmod(0)
    try:
        with pytest.raises(ToolError) as e:
            call(ctx, "compile_latex", path="q.tex")
    finally:
        locked.chmod(0o755)
    print(e.value)
    assert "locked cannot be listed" in str(e.value)
    assert not (ctx.workspace / "q.pdf").exists()


def test_compile_latex_refuses_a_folder_too_large_to_check(ctx, monkeypatch):
    from orchestrator.tools import documents

    need("pdflatex", NEEDS_TEX)
    monkeypatch.setattr(documents, "MAX_LATEX_FOLDER_ENTRIES", 5)
    for i in range(6):
        (ctx.workspace / f"f{i}.txt").write_text("x")
    (ctx.workspace / "q.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    with pytest.raises(ToolError, match=r"over 5 files and folders, too many to check for links: move "
                                        r"the document and its files into a folder of their own"):
        call(ctx, "compile_latex", path="q.tex")
    assert not (ctx.workspace / "q.pdf").exists()
    (ctx.workspace / "up").symlink_to(ctx.workspace)  # a link to the workspace itself stays inside
    monkeypatch.setattr(documents, "MAX_LATEX_FOLDER_ENTRIES", 100)
    assert call(ctx, "compile_latex", path="q.tex")["pdf"] == "q.pdf"


def test_compile_latex_takes_a_document_beside_a_large_folder(ctx):
    """A node_modules of 20 001 files (one past the old cap) beside a root-level document: the search
    takes it (its cap is 200 000) and the document compiles."""
    import time

    need("pdflatex", NEEDS_TEX)
    for i in range(41):
        folder = ctx.workspace / "node_modules" / f"pkg{i}"
        folder.mkdir(parents=True)
        for j in range(487):
            (folder / f"f{j}.js").touch()
    (ctx.workspace / "q.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    began = time.monotonic()
    assert call(ctx, "compile_latex", path="q.tex")["pdf"] == "q.pdf"
    print(f"compiled beside 20 009 entries in {time.monotonic() - began:.2f} s")


def test_compile_latex_errors(ctx):
    need("pdflatex", NEEDS_TEX)
    with pytest.raises(ToolError, match="no such file"):
        call(ctx, "compile_latex", path="none.tex")
    (ctx.workspace / "a.tex").write_text("x")
    with pytest.raises(ToolError, match="engine"):
        call(ctx, "compile_latex", path="a.tex", engine="rm")
    with pytest.raises(ToolError, match="bibliography"):
        call(ctx, "compile_latex", path="a.tex", bibliography="zotero")
    (ctx.workspace / "empty.tex").write_text("\\documentclass{article}\n\\usepackage{nosuchpackage}\n")
    with pytest.raises(ToolError, match="no PDF"):
        call(ctx, "compile_latex", path="empty.tex")


def test_missing_latex_names_every_installer(ctx, monkeypatch, tmp_path):
    (ctx.workspace / "a.tex").write_text("x")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ToolError) as e:
        call(ctx, "compile_latex", path="a.tex")
    for hint in ("brew install", "apt-get install", "conda install"):
        assert hint in str(e.value)
