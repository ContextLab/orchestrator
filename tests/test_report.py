"""The readable report every run writes (report.md, and report.pdf on request), from real runs of
deterministic pipelines: no model is called, so every value in the report is known exactly."""

import shutil
import subprocess

import pytest

from orchestrator import run
from orchestrator.report import write_report

PIPELINE = """
    name: shop-summary
    description: Summarize a small order list.
    inputs:
      customer: string
    steps:
      - id: orders
        value: >-
          [{"item": "tea", "qty": 2, "note": "a | b"}, {"item": "cups", "qty": 6, "note": None}]
      - id: memo
        value: '"# Memo\\n\\nAll orders are in.\\n\\n## Detail\\n\\nNothing missing."'
      - id: save
        tool: write_file
        args: {path: "memo.md", content: $memo}
    outputs:
      memo: $memo
      orders: $orders
      total: sum([o.qty for o in $orders])
      tags: '["fast", "paid"]'
      summary: '{"customer": $inputs.customer, "count": len($orders)}'
"""


def test_every_run_writes_a_readable_report(write_pipeline):
    p = write_pipeline(PIPELINE)
    result = run(p, {"customer": "Ada"}, runs_dir=p.base_dir / "runs", echo=None)
    text = (result.run_dir / "report.md").read_text()
    print(text)
    assert result.report == result.run_dir / "report.md"
    lines = text.splitlines()
    assert lines[0] == "# shop-summary"
    assert "Summarize a small order list." in text
    assert "- **customer**: Ada" in text
    # markdown text output: its headings move below the report's own "## Memo"
    assert "## Memo" in lines and "### Memo" in lines and "#### Detail" in lines
    # a list of flat records becomes a table; pipes in cells are escaped, null cells are empty
    assert "| item | qty | note |" in lines
    assert "| tea | 2 | a \\| b |" in lines
    assert "| cups | 6 |  |" in lines
    assert "## Total" in lines and "8" in lines
    assert "- fast" in lines and "- paid" in lines
    assert "- **customer**: Ada" in lines and "- **count**: 2" in lines
    # files the run left in the workspace are listed
    assert "- `memo.md` (" in text


def test_report_shows_nested_records_and_empty_values(tmp_path):
    path = write_report("t", None, {"long": "x" * 1000}, {
        "papers": [{"title": "A", "authors": ["x", "y"]}],
        "nothing": [],
        "missing": None,
    }, tmp_path, tmp_path / "no-workspace", seconds=1.0, tokens=1234, warnings=["slow step"])
    text = path.read_text()
    print(text)
    assert "1,234 tokens" in text
    assert "(1,000 characters)" in text  # long inputs are shortened
    assert "### 1" in text and "- **title**: A" in text and "#### authors" in text
    assert text.count("_none_") == 2
    assert "## Warnings" in text and "- slow step" in text
    assert "## Files written" not in text


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc is not installed")
def test_pdf_report_is_a_real_pdf(write_pipeline):
    p = write_pipeline(PIPELINE)
    result = run(p, {"customer": "Ada"}, runs_dir=p.base_dir / "runs", echo=None, pdf=True)
    pdf = result.run_dir / "report.pdf"
    data = pdf.read_bytes()
    print(pdf, len(data), "bytes")
    assert data.startswith(b"%PDF-") and len(data) > 5000


@pytest.mark.skipif(shutil.which("pandoc") is None or shutil.which("pdftotext") is None,
                    reason="needs pandoc and pdftotext")
def test_pdf_report_treats_raw_latex_in_outputs_as_text(tmp_path):
    from orchestrator.report import report_pdf
    secret = tmp_path / "secret.tex"
    secret.write_text("TOPSECRET")
    attack = f"\\input{{{secret}}} and $\\input{{{secret}}}$ and $x$"
    md = write_report("t", None, {}, {"text": attack}, tmp_path, tmp_path / "ws",
                      seconds=0, tokens=0, warnings=[])
    def pdf_text(pdf):
        return subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True).stdout

    # control: plain pandoc reads the file the LaTeX names into the PDF
    unsafe = tmp_path / "unsafe.pdf"
    subprocess.run(["pandoc", str(md), "-o", str(unsafe)], check=True)
    assert "TOPSECRET" in pdf_text(unsafe)
    text = pdf_text(report_pdf(md, tmp_path / "ws"))
    print(md.read_text(), text)
    assert "TOPSECRET" not in text and "and $x$" in text  # TeX math is shown as typed, not run


@pytest.mark.skipif(shutil.which("pandoc") is None or shutil.which("pdfimages") is None,
                    reason="needs pandoc and pdfimages")
def test_pdf_report_draws_images_only_from_the_workspace(tmp_path):
    from orchestrator.report import report_pdf
    ws = tmp_path / "ws"
    ws.mkdir()
    picture = _png()
    (ws / "figure.png").write_bytes(picture)
    outside = tmp_path / "private.png"
    outside.write_bytes(picture)

    def images(text):
        md = write_report("t", None, {}, {"text": text}, tmp_path, ws, seconds=0, tokens=0, warnings=[])
        listing = subprocess.run(["pdfimages", "-list", str(report_pdf(md, ws))], capture_output=True,
                                 text=True, check=True).stdout
        print(text, listing)
        return sum(1 for line in listing.splitlines()[2:] if " image " in line)

    assert images("![a figure](figure.png)") == 1
    assert images(f"![leak]({outside})") == 0
    assert images("![leak](../private.png)") == 0
    assert images("![leak](%2e%2e/private.png)") == 0
    assert images("![leak](sub/%2E%2E/%2E%2E/private.png)") == 0


def _png() -> bytes:
    """A real 2x2 PNG, built with the standard library."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"".join(b"\x00" + b"\xff\x00\x00" * 2 for _ in range(2))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def test_a_pdf_that_takes_too_long_is_a_report_error_and_leaves_nothing_running(tmp_path, monkeypatch):
    """pandoc and its LaTeX run take far more than 0.05 s: the whole process group is stopped and
    the error says what to do."""
    import os

    from orchestrator.report import ReportError, report_pdf

    if shutil.which("pandoc") is None or shutil.which("pdflatex") is None:
        pytest.skip("pandoc and pdflatex are needed: brew install pandoc; brew install --cask mactex-no-gui")
    md = write_report("slow", None, {}, {"text": "Some text."}, tmp_path, tmp_path / "ws",
                      seconds=0, tokens=0, warnings=[])
    marker = f"orchestrator-report-test-{os.getpid()}"
    monkeypatch.setenv("ORCH_REPORT_TEST_MARKER", marker)  # pandoc's children inherit it
    with pytest.raises(ReportError, match=r"did not finish within 0\.05 s") as e:
        report_pdf(md, tmp_path / "ws", timeout=0.05)
    print(e.value)
    assert "shorten" in str(e.value)
    assert not md.with_suffix(".pdf").exists()
    left = subprocess.run(["pgrep", "-f", "pdflatex|pandoc"], capture_output=True, text=True).stdout.split()
    mine = [pid for pid in left
            if marker in subprocess.run(["ps", "eww", "-o", "command=", "-p", pid], capture_output=True,
                                        text=True).stdout]
    assert mine == [], "pandoc and the LaTeX engine it started were stopped"
