"""The readable report every run writes (report.md, and report.pdf on request), from real runs of
deterministic pipelines: no model is called, so every value in the report is known exactly."""

import asyncio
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


@pytest.mark.skipif(shutil.which("pandoc") is None or shutil.which("pdflatex") is None,
                    reason="needs pandoc and pdflatex")
def test_pdf_report_is_a_real_pdf(write_pipeline):
    p = write_pipeline(PIPELINE)
    result = run(p, {"customer": "Ada"}, runs_dir=p.base_dir / "runs", echo=None, pdf=True)
    pdf = result.run_dir / "report.pdf"
    data = pdf.read_bytes()
    print(pdf, len(data), "bytes")
    assert data.startswith(b"%PDF-") and len(data) > 5000


@pytest.mark.skipif(any(shutil.which(p) is None for p in ("pandoc", "pdflatex", "pdftotext")),
                    reason="needs pandoc, pdflatex and pdftotext")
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
    text = pdf_text(asyncio.run(report_pdf(md, tmp_path / "ws")))
    print(md.read_text(), text)
    assert "TOPSECRET" not in text and "and $x$" in text  # TeX math is shown as typed, not run


@pytest.mark.skipif(any(shutil.which(p) is None for p in ("pandoc", "pdflatex", "pdfimages")),
                    reason="needs pandoc, pdflatex and pdfimages")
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
        listing = subprocess.run(["pdfimages", "-list", str(asyncio.run(report_pdf(md, ws)))],
                                 capture_output=True, text=True, check=True).stdout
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


def _engines_of_pandoc(marker: str) -> set[str]:
    """Process ids of the children (the LaTeX engine) of every running pandoc whose environment holds
    ``marker``, read from the real process table."""
    found = set()
    for pid in subprocess.run(["pgrep", "-x", "pandoc"], capture_output=True, text=True).stdout.split():
        command = subprocess.run(["ps", "eww", "-o", "command=", "-p", pid], capture_output=True,
                                 text=True).stdout
        if marker in command:
            found |= set(subprocess.run(["pgrep", "-P", pid], capture_output=True, text=True).stdout.split())
    return found


def _alive(pids: set[str]) -> set[str]:
    return {pid for pid in pids
            if subprocess.run(["ps", "-o", "stat=", "-p", pid], capture_output=True, text=True).stdout.strip()
            not in ("", "Z")}


def _convert_watching(md, ws, timeout, marker):
    """report_pdf in a thread, while the process table is polled for its LaTeX engine: (the result or
    the exception, seconds until the engine was first seen or None, the engine pids seen)."""
    import concurrent.futures
    import time

    from orchestrator.report import report_pdf

    began, first, seen = time.monotonic(), None, set()
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        job = pool.submit(asyncio.run, report_pdf(md, ws, timeout=timeout))
        while not job.done():
            engines = _engines_of_pandoc(marker)
            if engines and first is None:
                first = time.monotonic() - began
            seen |= engines
            time.sleep(0.05)
        outcome = job.exception() or job.result()
    return outcome, first, seen


def test_a_pdf_that_takes_too_long_stops_the_engine_and_leaves_no_files(tmp_path, monkeypatch):
    """A long document, converted once to see when pandoc starts the LaTeX engine and when it ends;
    then again with the limit set halfway through the engine's run. The limit must land while the
    engine runs; afterwards no engine pandoc started may be left running, the error says what to do,
    no PDF is left, and nothing pandoc wrote is left in the temporary folder (pandoc, killed, cannot
    clean up after itself)."""
    import os
    import tempfile
    import time

    from orchestrator.report import ReportError

    if shutil.which("pandoc") is None or shutil.which("pdflatex") is None:
        pytest.skip("pandoc and pdflatex are needed: brew install pandoc; brew install --cask mactex-no-gui")
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp_root))
    monkeypatch.setattr(tempfile, "tempdir", str(temp_root))
    marker = f"orchestrator-report-test-{os.getpid()}"
    monkeypatch.setenv("ORCH_REPORT_TEST_MARKER", marker)  # pandoc and its children inherit it
    line = "Paragraph {} has words enough to fill a line of the page. " * 3
    text = "\n\n".join(line.format(*[i] * 3) for i in range(10_000))
    md = write_report("slow", None, {}, {"text": text}, tmp_path, tmp_path / "ws",
                      seconds=0, tokens=0, warnings=[])

    began = time.monotonic()
    pdf, first, _ = _convert_watching(md, tmp_path / "ws", 300, marker)
    total = time.monotonic() - began
    print(f"engine started after {first} s; the PDF took {total:.1f} s")
    assert pdf == md.with_suffix(".pdf") and first is not None and total - first > 1
    pdf.unlink()
    assert list(temp_root.iterdir()) == []

    limit = round(first + (total - first) / 2, 2)
    error, first, seen = _convert_watching(md, tmp_path / "ws", limit, marker)
    print(f"limit {limit} s; engine seen after {first} s: {seen}; {error}")
    assert isinstance(error, ReportError) and f"did not finish within {limit:g} s" in str(error)
    assert "shorten" in str(error)
    assert seen, "the limit must land while the LaTeX engine runs"
    assert _alive(seen) == set() and _engines_of_pandoc(marker) == set()
    left = subprocess.run(["pgrep", "-f", "pdflatex|pandoc"], capture_output=True, text=True).stdout.split()
    assert [pid for pid in left if marker in subprocess.run(["ps", "eww", "-o", "command=", "-p", pid],
                                                            capture_output=True, text=True).stdout] == []
    assert not md.with_suffix(".pdf").exists()
    assert list(temp_root.rglob("*")) == [], "nothing pandoc wrote is left in the temporary folder"


def test_a_pdf_report_is_built_off_the_event_loop(tmp_path):
    """--pdf: a real, slow pandoc run (several seconds) while a ticker task shares the run's event
    loop. The ticker must keep turning: no gap between its ticks may come near the build's length."""
    import time

    from orchestrator import load_pipeline
    from orchestrator.runtime import arun

    if shutil.which("pandoc") is None or shutil.which("pdflatex") is None:
        pytest.skip("pandoc and pdflatex are needed: brew install pandoc; brew install --cask mactex-no-gui")
    (tmp_path / "helpers.py").write_text(
        "def long_text() -> str:\n"
        "    line = 'Paragraph {} has words enough to fill a line of the page. ' * 3\n"
        "    return '\\n\\n'.join(line.format(i, i, i) for i in range(6_000))\n")
    (tmp_path / "pipeline.yaml").write_text(
        "name: long-report\nsteps:\n  - id: text\n    function: helpers.py:long_text\n    output: string\n"
        "outputs:\n  text: $text\n")

    async def scenario():
        ticks, done = [], asyncio.Event()

        async def ticker():
            while not done.is_set():
                ticks.append(time.monotonic())
                await asyncio.sleep(0.05)

        task = asyncio.create_task(ticker())
        began = time.monotonic()
        result = await arun(load_pipeline(tmp_path / "pipeline.yaml"), runs_dir=tmp_path / "runs",
                            workspace=tmp_path, echo=None, pdf=True)
        took = time.monotonic() - began
        done.set()
        await task
        return result, ticks, took

    result, ticks, took = asyncio.run(scenario())
    gap = max((b - a for a, b in zip(ticks, ticks[1:], strict=False)), default=took)
    print(f"run took {took:.1f} s; {len(ticks)} ticks; longest gap {gap:.2f} s")
    assert (result.run_dir / "report.pdf").read_bytes().startswith(b"%PDF-")
    assert took > 2, "the build must be slow enough to show a frozen loop"
    assert gap < 1, "the event loop kept turning while the PDF was built"


def test_ctrl_c_during_a_pdf_report_stops_the_build(tmp_path):
    """--pdf, interrupted: a real CLI process resumes an earlier run (whose report.pdf is kept) and
    builds a slow PDF report; once pandoc's LaTeX engine runs, the process gets a real SIGINT (what
    Ctrl-C sends). It must exit within a couple of seconds, not when the build would have ended; no
    pandoc or engine it started may be left running; the earlier report.pdf must be intact; nothing
    may be left in the temporary folder, nor a part file in the run folder; and the CLI says it was
    interrupted and exits with 130 (the shell's code for Ctrl-C), without a traceback."""
    import os
    import signal
    import sys
    import time

    if shutil.which("pandoc") is None or shutil.which("pdflatex") is None:
        pytest.skip("pandoc and pdflatex are needed: brew install pandoc; brew install --cask mactex-no-gui")
    (tmp_path / "helpers.py").write_text(
        "def long_text() -> str:\n"
        "    line = 'Paragraph {} has words enough to fill a line of the page. ' * 3\n"
        "    return '\\n\\n'.join(line.format(i, i, i) for i in range(60_000))\n")
    (tmp_path / "pipeline.yaml").write_text(
        "name: long-report\nsteps:\n  - id: text\n    function: helpers.py:long_text\n    output: string\n"
        "outputs:\n  text: $text\n")
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    marker = f"orchestrator-ctrl-c-test-{os.getpid()}"
    env = os.environ | {"TMPDIR": str(temp_root), "ORCH_REPORT_TEST_MARKER": marker}
    cli = [sys.executable, "-m", "orchestrator.cli", "run", str(tmp_path / "pipeline.yaml"), "--quiet",
           "--runs-dir", str(tmp_path / "runs"), "--workspace", str(tmp_path / "ws")]
    subprocess.run(cli, env=env, check=True, capture_output=True, timeout=120)
    run_dir = next((tmp_path / "runs").iterdir())
    earlier = b"%PDF-1.4 the report an earlier run made\n"
    (run_dir / "report.pdf").write_bytes(earlier)

    proc = subprocess.Popen([*cli, "--resume", str(run_dir), "--pdf"], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    began, seen = time.monotonic(), set()
    try:
        while not seen and proc.poll() is None and time.monotonic() - began < 120:
            seen = _engines_of_pandoc(marker)
            time.sleep(0.05)
        print(f"engine seen after {time.monotonic() - began:.1f} s: {seen}")
        assert seen, "the LaTeX engine must be running when Ctrl-C comes"
        time.sleep(0.5)
        proc.send_signal(signal.SIGINT)
        sent = time.monotonic()
        _, stderr = proc.communicate(timeout=120)
        took = time.monotonic() - sent
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    print(f"exit {proc.returncode} {took:.2f} s after SIGINT; stderr tail: {stderr[-300:]!r}")
    assert took < 3, "Ctrl-C must stop the build, not wait for it"
    assert proc.returncode == 130 and "Traceback" not in stderr and "interrupted" in stderr
    assert _alive(seen) == set() and _engines_of_pandoc(marker) == set()
    left = subprocess.run(["pgrep", "-f", "pdflatex|pandoc"], capture_output=True, text=True).stdout.split()
    assert [pid for pid in left if marker in subprocess.run(["ps", "eww", "-o", "command=", "-p", pid],
                                                            capture_output=True, text=True).stdout] == []
    assert (run_dir / "report.pdf").read_bytes() == earlier
    assert sorted(p.name for p in run_dir.iterdir() if p.name.startswith(".report.pdf")) == []
    assert list(temp_root.rglob("*")) == [], "nothing is left in the temporary folder"


def test_ctrl_c_during_a_step_is_recorded_and_reported(tmp_path):
    """A real CLI run is stopped with a real SIGINT (what Ctrl-C sends) while a step is waiting. Its
    record must say so: the last event is run_interrupted, with the token totals so far and the
    seconds, after the waiting step's step_start; report.md says the run was interrupted and lists no
    outputs (an earlier report.md in the folder is replaced, so it cannot pass for this run); and a
    resume of the run says the run it resumes was interrupted."""
    import json
    import os
    import signal
    import sys
    import time

    (tmp_path / "pipeline.yaml").write_text(
        "name: pause\ninputs:\n  seconds: number\nsteps:\n  - id: first\n    value: '\"started\"'\n"
        "  - id: pause\n    tool: wait\n    args: {seconds: $inputs.seconds}\noutputs:\n  first: $first\n")
    cli = [sys.executable, "-m", "orchestrator.cli", "run", str(tmp_path / "pipeline.yaml"),
           "--runs-dir", str(tmp_path / "runs"), "--workspace", str(tmp_path / "ws")]
    subprocess.run([*cli, "-i", "seconds=0", "--quiet"], check=True, capture_output=True, timeout=120)
    run_dir = next((tmp_path / "runs").iterdir())
    assert "## First" in (run_dir / "report.md").read_text()  # the finished run's report
    events = run_dir / "events.jsonl"

    def records() -> list[dict]:
        return [json.loads(line) for line in events.read_text().splitlines() if line.strip()]

    earlier = len(records())  # the finished run's events; the resumed run's come after them
    proc = subprocess.Popen([*cli, "-i", "seconds=60", "--resume", str(run_dir)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=os.environ | {"PYTHONUNBUFFERED": "1"})
    try:
        began = time.monotonic()
        while proc.poll() is None and time.monotonic() - began < 60:
            if any(r["event"] == "step_start" and r["path"] == "pause" for r in records()[earlier:]):
                break
            time.sleep(0.05)
        assert proc.poll() is None, "the run must still be waiting when Ctrl-C comes"
        time.sleep(0.3)
        proc.send_signal(signal.SIGINT)
        _, stderr = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    print(f"exit {proc.returncode}; stderr: {stderr!r}")
    assert proc.returncode == 130 and "Traceback" not in stderr and "interrupted" in stderr
    tail = records()[-2:]
    print(tail)
    assert tail[0]["event"] == "step_start" and tail[0]["path"] == "pause"
    assert tail[1]["event"] == "run_interrupted" and tail[1]["usage"] == {}, tail[1]
    assert 0.3 <= tail[1]["seconds"] < 30, tail[1]
    report = (run_dir / "report.md").read_text()
    print(report)
    assert "interrupted" in report and "## First" not in report

    again = subprocess.run([*cli, "-i", "seconds=0", "--resume", str(run_dir)], capture_output=True,
                           text=True, timeout=120)
    print(again.stderr)
    assert again.returncode == 0 and "the run it resumes was interrupted" in again.stderr


def test_a_resume_after_a_killed_resume_says_the_run_has_no_ending(tmp_path):
    """A real CLI run finishes; a resume of it is killed (SIGKILL, so nothing is recorded) while a step
    waits. Resuming again must not say the run it resumes finished (the first run's run_done): the
    killed resume, the latest, left no ending."""
    import json
    import os
    import signal
    import sys
    import time

    (tmp_path / "pipeline.yaml").write_text(
        "name: pause\ninputs:\n  seconds: number\nsteps:\n  - id: pause\n    tool: wait\n"
        "    args: {seconds: $inputs.seconds}\n")
    cli = [sys.executable, "-m", "orchestrator.cli", "run", str(tmp_path / "pipeline.yaml"),
           "--runs-dir", str(tmp_path / "runs"), "--workspace", str(tmp_path / "ws")]
    subprocess.run([*cli, "-i", "seconds=0", "--quiet"], check=True, capture_output=True, timeout=120)
    run_dir = next((tmp_path / "runs").iterdir())
    events = run_dir / "events.jsonl"

    def records() -> list[dict]:
        return [json.loads(line) for line in events.read_text().splitlines() if line.strip()]

    earlier = len(records())
    proc = subprocess.Popen([*cli, "-i", "seconds=60", "--resume", str(run_dir)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=os.environ | {"PYTHONUNBUFFERED": "1"})
    try:
        began = time.monotonic()
        while proc.poll() is None and time.monotonic() - began < 60:
            if any(r["event"] == "step_start" for r in records()[earlier:]):
                break
            time.sleep(0.05)
        assert proc.poll() is None, "the resume must still be waiting when it is killed"
        proc.send_signal(signal.SIGKILL)
        proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    print([r["event"] for r in records()])
    again = subprocess.run([*cli, "-i", "seconds=0", "--resume", str(run_dir)], capture_output=True,
                           text=True, timeout=120)
    print(again.stderr)
    assert again.returncode == 0
    assert "the run it resumes has no record of how it ended" in again.stderr
