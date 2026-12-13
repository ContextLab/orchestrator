"""read_file line ranges, edit_file replace_all and apply_patch: real files in a temporary workspace."""

import asyncio
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError, call_tool
from orchestrator.tools.core import MAX_OUTPUT_CHARS


def call(ctx: ToolContext, name: str, **args):
    return asyncio.run(BUILTIN_TOOLS[name].fn(ctx, **args))


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "ws").mkdir()
    return ToolContext(tmp_path / "ws")


def write(ctx: ToolContext, name: str, text: str) -> Path:
    p = ctx.workspace / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def git_diff(tmp_path: Path, before: dict[str, str], after: dict[str, str]) -> str:
    """A real unified diff, made by git, between two versions of some files."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed (needed to make real unified diffs)")
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false"]

    def run(*args: str) -> str:
        return subprocess.run([*git, *args], cwd=repo, check=True, capture_output=True, text=True).stdout

    run("init", "-q")
    for name, text in before.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    run("add", "-A")
    run("commit", "-q", "-m", "x")
    for name in before:
        (repo / name).unlink()
    for name, text in after.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    run("add", "-A")
    return run("diff", "--cached", "--unified=1")


def test_registered_schemas():
    assert "apply_patch" in BUILTIN_TOOLS and "apply_patch" not in CODE_TOOLS
    read = BUILTIN_TOOLS["read_file"].parameters["properties"]
    assert read["start_line"]["type"] == ["integer", "null"] and "context" not in read
    assert BUILTIN_TOOLS["edit_file"].parameters["properties"]["replace_all"]["type"] == ["boolean", "null"]
    assert BUILTIN_TOOLS["read_file"].description.startswith("Read a text file from the workspace.")


def test_read_lines_2_to_3_of_5(ctx):
    write(ctx, "f.txt", "one\ntwo\nthree\nfour\nfive\n")
    assert call(ctx, "read_file", path="f.txt", start_line=2, end_line=3) == {
        "path": "f.txt", "content": "two\nthree\n", "total_lines": 5, "truncated": False}
    assert call(ctx, "read_file", path="f.txt", start_line=4)["content"] == "four\nfive\n"
    assert call(ctx, "read_file", path="f.txt", end_line=1)["content"] == "one\n"
    assert call(ctx, "read_file", path="f.txt", end_line=99)["content"].count("\n") == 5
    assert call(ctx, "read_file", path="f.txt")["total_lines"] == 5


@pytest.mark.parametrize("start, end, message", [(0, 2, "bad start_line"), (3, 2, "bad line range"),
                                                 (9, None, "past the end")])
def test_read_bad_ranges(ctx, start, end, message):
    write(ctx, "f.txt", "a\nb\nc\n")
    with pytest.raises(ToolError, match=message):
        call(ctx, "read_file", path="f.txt", start_line=start, end_line=end)


def test_read_output_is_capped(ctx):
    write(ctx, "big.txt", "x" * 50_000)
    result = call(ctx, "read_file", path="big.txt")
    print(result["content"][-200:])
    assert len(result["content"]) < 21_000 and result["truncated"] is True
    assert "line 1 alone is longer than 20000 characters" in result["content"][-300:]
    assert result["total_lines"] == 1


def test_a_range_that_ends_on_a_long_line_says_it_was_cut(ctx):
    """The note names a way on that works: a start_line that returns new text, or, for a line longer
    than the limit by itself, that read_file cannot return the rest of it."""
    write(ctx, "long.txt", "a\n" + "x" * 30000 + "\nlast\n")
    first = call(ctx, "read_file", path="long.txt")
    print(first["content"][-200:])
    assert first["truncated"] is True and "read on with start_line 2" in first["content"][-200:]
    result = call(ctx, "read_file", path="long.txt", start_line=2, end_line=2)
    print(result["content"][-300:], result["truncated"], result["total_lines"])
    assert result["truncated"] is True and result["total_lines"] == 3
    assert result["content"].startswith("x" * 20000)
    assert "read on with start_line" not in result["content"], "start_line 2 would return the same text"
    assert "line 2 alone is longer than 20000 characters" in result["content"][-300:]
    assert "read_file cannot return the rest of it" in result["content"][-300:]
    whole = call(ctx, "read_file", path="long.txt", start_line=3, end_line=3)
    assert whole == {"path": "long.txt", "content": "last\n", "total_lines": 3, "truncated": False}


@pytest.mark.parametrize("length", [19_999, 20_000, 20_001])
def test_the_note_after_a_long_first_line_is_true(ctx, length):
    """A first line of 19,999 or 20,000 characters is returned whole (only a newline may fall past the
    limit), so the note says to read on with start_line 2; one of 20,001 is cut, and the note says so
    and that start_line 2 reads the lines after it. Reading only that line is not truncated unless it
    is longer than the limit."""
    write(ctx, "f.txt", "x" * length + "\nsecond\nthird\n")
    result = call(ctx, "read_file", path="f.txt")
    note = result["content"][min(length, MAX_OUTPUT_CHARS):]
    print(length, repr(note))
    assert result["truncated"] is True and result["content"].startswith("x" * min(length, MAX_OUTPUT_CHARS))
    if length <= MAX_OUTPUT_CHARS:
        assert "read on with start_line 2" in note and "cannot return" not in note
    else:
        assert "line 1 alone is longer than 20000 characters" in note
        assert "read_file cannot return the rest of it" in note
        assert "start_line 2 reads the lines after it" in note
    alone = call(ctx, "read_file", path="f.txt", start_line=1, end_line=1)
    print(repr(alone["content"][-120:]))
    assert alone["truncated"] is (length > MAX_OUTPUT_CHARS)
    if length <= MAX_OUTPUT_CHARS:
        assert alone["content"].rstrip("\n") == "x" * length
    assert call(ctx, "read_file", path="f.txt", start_line=2)["content"] == "second\nthird\n"


@pytest.mark.parametrize("length", [19_999, 20_000, 20_001])
@pytest.mark.parametrize("ending", ["\n", ""])
def test_a_long_last_line_is_returned_byte_for_byte(ctx, length, ending):
    """A file of one line of 19,999 / 20,000 / 20,001 characters, with and without a final newline:
    where nothing is cut, the content equals the file exactly (its final newline included)."""
    text = "x" * length + ending
    write(ctx, "f.txt", text)
    result = call(ctx, "read_file", path="f.txt")
    print(length, repr(ending), result["truncated"], repr(result["content"][-80:]))
    if length <= MAX_OUTPUT_CHARS:
        assert result["content"] == text and result["truncated"] is False
    else:
        assert result["truncated"] is True and result["content"].startswith("x" * MAX_OUTPUT_CHARS)
    assert result["total_lines"] == 1


@pytest.mark.parametrize("text", ["\n" * 50_000, "x" * 20_000 + "\n" * 30_000, "y" * 19_999 + "\n" * 30_000],
                         ids=["only-newlines", "full-line-then-blank-lines", "short-line-then-blank-lines"])
def test_blank_lines_past_the_limit_are_cut(ctx, text):
    """A newline may pass the limit only to end the line being read; a blank line that starts once the
    limit is used up is cut like any other, so the content stays bounded, truncated is true, and the
    note names the line to read on from (which really returns the next text)."""
    write(ctx, "f.txt", text)
    result = call(ctx, "read_file", path="f.txt")
    note = result["content"][result["content"].rindex("\n... ["):]
    print(len(result["content"]), result["truncated"], repr(note))
    assert result["truncated"] is True and len(result["content"]) < MAX_OUTPUT_CHARS + 200
    line = int(re.search(r"read on with start_line (\d+)", note)[1])
    returned = result["content"][:-len(note)]
    assert returned == "".join(text.splitlines(keepends=True)[:line - 1])
    assert call(ctx, "read_file", path="f.txt", start_line=line)["content"].startswith("\n")


def test_read_counts_lines_like_universal_newlines(ctx):
    (ctx.workspace / "nl.txt").write_bytes(b"a\r\nb\rc\nd")
    result = call(ctx, "read_file", path="nl.txt")
    assert result == {"path": "nl.txt", "content": "a\nb\nc\nd", "total_lines": 4, "truncated": False}
    assert call(ctx, "read_file", path="nl.txt", start_line=4)["content"] == "d"


def test_read_a_few_lines_of_a_large_file_streams_it(ctx):
    """Lines 1-3 of a 60 MB file: read_file must not hold the whole file in memory."""
    import time
    import tracemalloc

    line = "0123456789" * 9 + "\n"  # 91 bytes
    with (ctx.workspace / "large.txt").open("w") as f:
        for _ in range(60):
            f.write(line * 11_000)
    lines = 60 * 11_000
    tracemalloc.start()
    start = time.monotonic()
    try:
        result = call(ctx, "read_file", path="large.txt", start_line=1, end_line=3)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    took = time.monotonic() - start
    print(f"took {took:.2f}s, peak {peak / 1e6:.1f} MB")
    assert result == {"path": "large.txt", "content": line * 3, "total_lines": lines, "truncated": False}
    assert peak < 10_000_000 and took < 10
    whole = call(ctx, "read_file", path="large.txt")
    assert whole["truncated"] is True and whole["total_lines"] == lines
    assert "start_line" in whole["content"][-200:]
    assert len(whole["content"]) < 21_000


_LONG = MAX_OUTPUT_CHARS + 1  # a line this long (newline not counted) cannot be returned whole
_READ_ON = re.compile(r"\n\.\.\. \[truncated at \d+ characters: read on with start_line (\d+)\] \.\.\.$")
_LONG_LINE = re.compile(r"\n\.\.\. \[truncated: line (\d+) alone is longer than \d+ characters and "
                        r"read_file cannot return the rest of it(; start_line (\d+) reads the lines after "
                        r"it)?, and shell or run_python, where the step has them, can read it in pieces\] "
                        r"\.\.\.$")


@pytest.mark.parametrize("data", [
    b"abcdef\n" * 5000,
    b"".join(b"%d %s\n" % (i, b"y" * (i * 37 % 9000)) for i in range(60)),
    b"short\n" * 3000 + b"z" * 15_000 + b"\n" + b"tail\n" * 4000 + b"w" * 19_000 + b"\n",
    b"abc\r\n" * 9000 + b"q" * 12_000 + b"\r\nend\r\n",
    b"line\n" * 7000 + b"no newline at the end",
    b"a\n" + b"b" * 30_000 + b"\nc\n" * 3000,
    b"x" * 50_000,
    b"x" * _LONG + b"\n",
], ids=["short-lines", "long-lines", "mixed", "crlf", "no-final-newline", "over-limit-line-inside",
        "single-over-limit-line", "single-over-limit-line-with-newline"])
def test_reading_on_from_each_note_returns_the_file(ctx, data):
    """Read a file from line 1, then from the start_line each note names, until a read is not
    truncated. Joined, the contents (notes taken off) must equal the file (line ends read as \\n, as
    read_file reads \\r\\n and \\r): no part of a line is returned twice and none is left out, except
    for a line too long to return, which the note must name truthfully (its first 20 000 characters
    come back, and start_line one past it is offered only when there is a line after it)."""
    (ctx.workspace / "f.txt").write_bytes(data)
    lines = data.decode().replace("\r\n", "\n").replace("\r", "\n").splitlines(keepends=True)
    expected = "".join(line if len(line.rstrip("\n")) <= MAX_OUTPUT_CHARS else line[:MAX_OUTPUT_CHARS]
                       for line in lines)
    joined, start, reads, flagged = "", 1, 0, []
    while True:
        result = call(ctx, "read_file", path="f.txt", start_line=start)
        reads += 1
        assert result["total_lines"] == len(lines) and reads < 100
        content = result["content"]
        if not result["truncated"]:
            joined += content
            break
        if match := _READ_ON.search(content):
            assert int(match[1]) > start, "a note must lead to new text"
            joined += content[:match.start()]
            start = int(match[1])
            continue
        match = _LONG_LINE.search(content)
        assert match, f"unexpected note: {content[-300:]!r}"
        line = int(match[1])
        flagged.append(line)
        assert line == start and len(lines[line - 1].rstrip("\n")) > MAX_OUTPUT_CHARS
        assert content[:match.start()] == lines[line - 1][:MAX_OUTPUT_CHARS]
        joined += content[:match.start()]
        if line == len(lines):
            assert match[2] is None, "no start_line past the last line is offered"
            break
        assert int(match[3]) == line + 1
        start = line + 1
    print(f"{len(lines)} lines in {reads} reads; long lines flagged: {flagged}")
    assert joined == expected
    assert flagged == [n for n, line in enumerate(lines, 1) if len(line.rstrip("\n")) > MAX_OUTPUT_CHARS]


def test_the_note_after_a_one_line_file_offers_no_line_past_the_end(ctx):
    """One line of 20,001 characters: start_line 2 is past the end (a ToolError), so the note must not
    offer it."""
    write(ctx, "f.txt", "x" * _LONG)
    result = call(ctx, "read_file", path="f.txt")
    note = result["content"][MAX_OUTPUT_CHARS:]
    print(repr(note))
    assert result["truncated"] is True and "line 1 alone is longer than 20000 characters" in note
    assert "start_line 2" not in note
    with pytest.raises(ToolError, match="past the end"):
        call(ctx, "read_file", path="f.txt", start_line=2)


def test_edit_replace_all_changes_three(ctx):
    p = write(ctx, "a.txt", "cat dog cat\ncat\n")
    assert call(ctx, "edit_file", path="a.txt", old="cat", new="owl", replace_all=True)["replaced"] == 3
    assert p.read_text() == "owl dog owl\nowl\n"


def test_edit_doubled_match_needs_replace_all(ctx):
    p = write(ctx, "a.txt", "aa aa")
    with pytest.raises(ToolError, match="occurs 2 times.*replace_all"):
        call(ctx, "edit_file", path="a.txt", old="aa", new="b")
    assert p.read_text() == "aa aa"
    with pytest.raises(ToolError, match="occurs 0 times"):
        call(ctx, "edit_file", path="a.txt", old="zz", new="b", replace_all=True)
    with pytest.raises(ToolError, match="'old' is empty"):
        call(ctx, "edit_file", path="a.txt", old="", new="b", replace_all=True)
    assert call(ctx, "edit_file", path="a.txt", old="aa aa", new="c")["replaced"] == 1


def test_patch_two_files_from_real_git_diff(ctx, tmp_path):
    before = {"a.py": "x = 1\ny = 2\nz = 3\n", "pkg/b.txt": "one\ntwo\nthree\nfour\n"}
    after = {"a.py": "x = 1\ny = 20\nz = 3\n", "pkg/b.txt": "one\ntwo\nthree\nfour\nfive\n"}
    for name, text in before.items():
        write(ctx, name, text)
    result = call(ctx, "apply_patch", patch=git_diff(tmp_path, before, after))
    assert result == {"files": ["a.py", "pkg/b.txt"]}
    for name, text in after.items():
        assert (ctx.workspace / name).read_text() == text


def test_patch_create_delete_and_no_trailing_newline(ctx, tmp_path):
    before = {"gone.txt": "bye\n", "tail.txt": "a\nb"}
    after = {"new/made.txt": "hello\nworld\n", "tail.txt": "a\nc"}
    for name, text in before.items():
        write(ctx, name, text)
    patch = git_diff(tmp_path, before, after)
    assert "No newline at end of file" in patch
    assert sorted(call(ctx, "apply_patch", patch=patch)["files"]) == ["gone.txt", "new/made.txt", "tail.txt"]
    assert not (ctx.workspace / "gone.txt").exists()
    assert (ctx.workspace / "new/made.txt").read_text() == "hello\nworld\n"
    assert (ctx.workspace / "tail.txt").read_text() == "a\nc"


def test_patch_hunk_found_when_line_numbers_are_off(ctx):
    p = write(ctx, "f.txt", "top\nextra\nextra2\na\nb\nc\n")
    call(ctx, "apply_patch", patch="--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n")
    assert p.read_text() == "top\nextra\nextra2\na\nB\nc\n"


def test_patch_failing_hunk_changes_nothing(ctx):
    a = write(ctx, "a.txt", "1\n2\n3\n")
    b = write(ctx, "b.txt", "x\ny\nz\n")
    patch = ("--- a/a.txt\n+++ b/a.txt\n@@ -1,3 +1,3 @@\n 1\n-2\n+two\n 3\n"
             "--- a/b.txt\n+++ b/b.txt\n@@ -1,3 +1,3 @@\n x\n-WRONG\n+Y\n z\n")
    with pytest.raises(ToolError, match="hunk 1 for b.txt does not match"):
        call(ctx, "apply_patch", patch=patch)
    assert a.read_text() == "1\n2\n3\n" and b.read_text() == "x\ny\nz\n"


@pytest.mark.parametrize("target", ["../escape.txt", "sub/../../escape.txt", "/etc/escape.txt"])
def test_patch_outside_target_refused_and_nothing_changed(ctx, tmp_path, target):
    a = write(ctx, "a.txt", "1\n")
    patch = ("--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-1\n+2\n"
             f"--- /dev/null\n+++ {target}\n@@ -0,0 +1 @@\n+bad\n")
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "apply_patch", patch=patch)
    assert a.read_text() == "1\n" and not (tmp_path / "escape.txt").exists()


def test_patch_through_symlink_out_of_workspace_refused(ctx, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "t.txt").write_text("1\n")
    (ctx.workspace / "link").symlink_to(outside)
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "apply_patch", patch="--- a/link/t.txt\n+++ b/link/t.txt\n@@ -1 +1 @@\n-1\n+2\n")
    assert (outside / "t.txt").read_text() == "1\n"


@pytest.mark.parametrize("patch, message", [
    ("just words", "no files in the patch"),
    ("--- a/f.txt\n+++ b/f.txt\n", "has no hunks"),
    ("--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n a\n", "patch ends inside a hunk"),
    ("--- a/f.txt\n+++ b/g.txt\n@@ -1 +1 @@\n-a\n+b\n", "renames are not supported"),
    ("--- a/missing.txt\n+++ b/missing.txt\n@@ -1 +1 @@\n-a\n+b\n", "no such file"),
    ("--- /dev/null\n+++ b/f.txt\n@@ -0,0 +1 @@\n+a\n", "already exists"),
])
def test_patch_errors(ctx, patch, message):
    write(ctx, "f.txt", "a\n")
    with pytest.raises(ToolError, match=message):
        call(ctx, "apply_patch", patch=patch)
    assert (ctx.workspace / "f.txt").read_text() == "a\n"


def test_patch_leaves_unicode_line_separators_alone(ctx):
    sep = "\f \v \x1c \x85    "
    p = write(ctx, "u.txt", f"a{sep}b\nc\nd\n")
    call(ctx, "apply_patch", patch="--- a/u.txt\n+++ b/u.txt\n@@ -3 +3 @@\n-d\n+D\n")
    assert p.read_bytes().decode() == f"a{sep}b\nc\nD\n"
    call(ctx, "apply_patch", patch=f"--- a/u.txt\n+++ b/u.txt\n@@ -1 +1 @@\n-a{sep}b\n+a{sep}B\n")
    assert p.read_bytes().decode() == f"a{sep}B\nc\nD\n"


def test_patch_keeps_crlf_line_endings(ctx):
    p = ctx.workspace / "w.txt"
    p.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    call(ctx, "apply_patch", patch="--- a/w.txt\n+++ b/w.txt\n@@ -2 +2 @@\n-two\r\n+TWO\r\n")
    assert p.read_bytes() == b"one\r\nTWO\r\nthree\r\n"


def test_patch_with_unwritable_new_path_changes_nothing(ctx):
    x = write(ctx, "x.txt", "1\n")
    write(ctx, "blk", "i am a file\n")
    patch = ("--- a/x.txt\n+++ b/x.txt\n@@ -1 +1 @@\n-1\n+2\n"
             "--- /dev/null\n+++ b/blk/new.txt\n@@ -0,0 +1 @@\n+n\n")
    with pytest.raises(ToolError, match="blk is a file, not a folder"):
        call(ctx, "apply_patch", patch=patch)
    assert x.read_text() == "1\n" and (ctx.workspace / "blk").read_text() == "i am a file\n"


# ---- find_files, search_files, move_file, copy_file, delete_file, file_info ----


@pytest.fixture
def outside(tmp_path):
    """A folder next to the workspace, with a secret file in it."""
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "secret.txt").write_text("TOPSECRET needle\n")
    return tmp_path / "out"


def symlink(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target)
    except OSError as e:
        pytest.skip(f"symlinks cannot be created here: {e}")


def test_new_tools_registered_and_not_code_tools():
    for name in ("find_files", "search_files", "move_file", "copy_file", "delete_file", "file_info"):
        assert name in BUILTIN_TOOLS and name not in CODE_TOOLS
    props = BUILTIN_TOOLS["search_files"].parameters["properties"]
    assert props["include"]["type"] == ["string", "null"] and "context" not in props
    assert BUILTIN_TOOLS["delete_file"].parameters["properties"]["recursive"]["type"] == ["boolean", "null"]


def test_find_files_nested_sorted_and_excludes_scratch(ctx):
    for name in ("b.py", "a.py", "pkg/z.py", "pkg/sub/y.py", "pkg/notes.txt", ".scratch/run/hidden.py"):
        write(ctx, name, "x")
    found = call(ctx, "find_files", pattern="**/*.py")["files"]
    assert found == sorted(found) == ["a.py", "b.py", "pkg/sub/y.py", "pkg/z.py"]
    assert call(ctx, "find_files", pattern="*.py", path="pkg")["files"] == ["pkg/z.py"]
    assert call(ctx, "find_files", pattern="*.rs")["files"] == []


def test_find_files_caps_and_flags_truncation(ctx):
    for i in range(1005):
        write(ctx, f"many/f{i:04}.txt", "")
    result = call(ctx, "find_files", pattern="**/*.txt")
    assert len(result["files"]) == 1000 and result["truncated"] is True
    assert call(ctx, "find_files", pattern="**/f000*.txt")["truncated"] is False


def test_find_files_does_not_follow_symlinks_out(ctx, outside):
    write(ctx, "real.txt", "x")
    symlink(ctx.workspace / "linkdir", outside)
    symlink(ctx.workspace / "linkfile.txt", outside / "secret.txt")
    assert call(ctx, "find_files", pattern="**/*")["files"] == ["real.txt"]
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "find_files", pattern="*", path="linkdir")
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "find_files", pattern="*", path="../out")


def test_find_files_bad_path(ctx):
    write(ctx, "f.txt", "x")
    with pytest.raises(ToolError, match="not a directory"):
        call(ctx, "find_files", pattern="*", path="f.txt")


def test_search_files_regex_with_context(ctx):
    write(ctx, "a.txt", "one\ntwo\nfoo 42\nfour\nfive\n")
    write(ctx, "b.txt", "nothing here\n")
    result = call(ctx, "search_files", pattern=r"foo \d+", context_lines=1)
    assert result == {"matches": [{"file": "a.txt", "line": 3, "text": "foo 42", "before": ["two"],
                                   "after": ["four"]}], "truncated": False}
    first = call(ctx, "search_files", pattern="one", context_lines=2)["matches"][0]
    assert first["before"] == [] and first["after"] == ["two", "foo 42"]


def test_search_files_include_names_only_and_empty(ctx):
    write(ctx, "a.py", "hit\nhit again\n")
    write(ctx, "sub/b.py", "hit\n")
    write(ctx, "c.txt", "hit\n")
    only_py = call(ctx, "search_files", pattern="hit", include="*.py")["matches"]
    assert [m["file"] for m in only_py] == ["a.py", "a.py", "sub/b.py"]
    names = call(ctx, "search_files", pattern="hit", names_only=True)["matches"]
    assert [m["file"] for m in names] == ["a.py", "c.txt", "sub/b.py"]
    assert call(ctx, "search_files", pattern="absent")["matches"] == []
    in_sub = call(ctx, "search_files", pattern="hit", path="sub")["matches"]
    assert [m["file"] for m in in_sub] == ["sub/b.py"]


def test_search_files_skips_binary_undecodable_and_scratch(ctx):
    write(ctx, "text.txt", "needle\n")
    (ctx.workspace / "bin.dat").write_bytes(b"needle\x00\x01\x02 needle")
    (ctx.workspace / "latin.txt").write_bytes("needle caf\xe9\n".encode("latin-1"))
    write(ctx, ".scratch/run/n.txt", "needle\n")
    matches = call(ctx, "search_files", pattern="needle")["matches"]
    assert [m["file"] for m in matches] == ["text.txt"]


def test_search_files_caps_matches_and_truncates_long_lines(ctx):
    write(ctx, "big.txt", "hit\n" * 5000)
    result = call(ctx, "search_files", pattern="hit", max_matches=10)
    assert len(result["matches"]) == 10 and result["truncated"] is True
    write(ctx, "small.txt", "hit\n" * 100)
    assert call(ctx, "search_files", pattern="hit", path="small.txt", max_matches=5000)["truncated"] is False
    write(ctx, "long.txt", "needle " + "x" * 1_000_000 + "\n")
    text = call(ctx, "search_files", pattern="needle", path="long.txt")["matches"][0]["text"]
    assert len(text) < 1000


def test_search_files_huge_file_is_not_read_whole(ctx):
    with open(ctx.workspace / "huge.txt", "wb") as f:
        f.seek(60 * 1024 * 1024)
        f.write(b"needle\n")
    write(ctx, "small.txt", "needle\n")
    result = call(ctx, "search_files", pattern="needle")
    assert [m["file"] for m in result["matches"]] == ["small.txt"]


def test_search_files_errors_and_symlinks(ctx, outside):
    write(ctx, "a.txt", "x\n")
    with pytest.raises(ToolError, match="not a valid regular expression"):
        call(ctx, "search_files", pattern="(")
    with pytest.raises(ToolError, match="max_matches"):
        call(ctx, "search_files", pattern="x", max_matches=0)
    for bad in (-1, 21):
        with pytest.raises(ToolError, match="context_lines"):
            call(ctx, "search_files", pattern="x", context_lines=bad)
    with pytest.raises(ToolError, match="no such file or folder"):
        call(ctx, "search_files", pattern="x", path="missing")
    symlink(ctx.workspace / "linkdir", outside)
    symlink(ctx.workspace / "linkfile.txt", outside / "secret.txt")
    assert call(ctx, "search_files", pattern="needle")["matches"] == []
    for escape in ("linkdir", "../out", "linkfile.txt"):
        with pytest.raises(ToolError, match="outside the workspace"):
            call(ctx, "search_files", pattern="needle", path=escape)


@pytest.fixture
def looped(ctx):
    """notes/ with two text files around a link that leads to itself (notes/m -> notes/m), a loop that
    cannot be followed."""
    write(ctx, "notes/a.txt", "needle a\n")
    write(ctx, "notes/z.txt", "needle z\n")
    symlink(ctx.workspace / "notes" / "m", ctx.workspace / "notes" / "m")
    return ctx


def test_find_files_skips_only_a_looping_link(looped):
    found = call(looped, "find_files", pattern="**/*")
    print(found)
    assert found == {"files": ["notes/a.txt", "notes/z.txt"], "truncated": False}


def test_search_files_skips_only_a_looping_link(looped):
    found = call(looped, "search_files", pattern="needle")["matches"]
    print(found)
    assert [m["file"] for m in found] == ["notes/a.txt", "notes/z.txt"]


def test_search_files_skips_a_file_it_cannot_read(ctx):
    """An unreadable file is skipped like a binary one; the rest is still searched."""
    import os

    write(ctx, "a.txt", "needle\n")
    locked = write(ctx, "b.txt", "needle\n")
    write(ctx, "c.txt", "needle\n")
    os.chmod(locked, 0)
    try:
        found = call(ctx, "search_files", pattern="needle")["matches"]
    finally:
        os.chmod(locked, 0o644)
    print(found)
    assert [m["file"] for m in found] == ["a.txt", "c.txt"]


def test_move_and_copy_round_trip(ctx):
    write(ctx, "a.txt", "hello\n")
    assert call(ctx, "copy_file", src="a.txt", dst="d/b.txt") == {"src": "a.txt", "dst": "d/b.txt"}
    assert (ctx.workspace / "a.txt").read_text() == (ctx.workspace / "d/b.txt").read_text() == "hello\n"
    call(ctx, "move_file", src="d/b.txt", dst="e/c.txt")
    assert not (ctx.workspace / "d/b.txt").exists() and (ctx.workspace / "e/c.txt").read_text() == "hello\n"
    call(ctx, "move_file", src="e/c.txt", dst="a2.txt")
    call(ctx, "move_file", src="a2.txt", dst="a3.txt")
    assert (ctx.workspace / "a3.txt").read_text() == "hello\n" and (ctx.workspace / "a.txt").exists()


def test_move_a_folder(ctx):
    write(ctx, "dir/x.txt", "x")
    call(ctx, "move_file", src="dir", dst="dir2")
    assert (ctx.workspace / "dir2/x.txt").read_text() == "x" and not (ctx.workspace / "dir").exists()


@pytest.mark.parametrize("src", ["ro/a.txt", "ro/sub"])
def test_a_failed_move_changes_nothing(ctx, src):
    """Out of a read-only folder a file or folder cannot be moved. The move fails with the system's
    reason and leaves everything as it was: no copy at the destination, no folder made for it, and
    the source whole."""
    write(ctx, "ro/a.txt", "a")
    write(ctx, "ro/sub/x.txt", "x")
    (ctx.workspace / "ro").chmod(0o555)
    try:
        with pytest.raises(ToolError) as e:
            asyncio.run(call_tool(BUILTIN_TOOLS["move_file"], ctx, {"src": src, "dst": "new/moved"}))
        print(e.value)
        after = sorted(str(p.relative_to(ctx.workspace)) for p in ctx.workspace.rglob("*"))
    finally:
        (ctx.workspace / "ro").chmod(0o755)
    assert str(e.value).startswith("Permission denied")
    assert after == ["ro", "ro/a.txt", "ro/sub", "ro/sub/x.txt"]
    assert (ctx.workspace / "ro/sub/x.txt").read_text() == "x"


def test_move_and_copy_refuse_existing_missing_and_folders(ctx):
    write(ctx, "a.txt", "a")
    write(ctx, "b.txt", "b")
    write(ctx, "dir/x.txt", "x")
    for name in ("move_file", "copy_file"):
        with pytest.raises(ToolError, match="already exists"):
            call(ctx, name, src="a.txt", dst="b.txt")
        with pytest.raises(ToolError, match="no such file"):
            call(ctx, name, src="nope.txt", dst="c.txt")
    with pytest.raises(ToolError, match="is a folder"):
        call(ctx, "copy_file", src="dir", dst="dir2")
    assert (ctx.workspace / "b.txt").read_text() == "b" and not (ctx.workspace / "c.txt").exists()


@pytest.mark.parametrize("name", ["move_file", "copy_file"])
def test_move_and_copy_refuse_escapes_in_src_and_dst(ctx, outside, name):
    write(ctx, "a.txt", "mine")
    symlink(ctx.workspace / "linkdir", outside)
    symlink(ctx.workspace / "linkfile.txt", outside / "secret.txt")
    for src, dst in [("a.txt", "../out/a.txt"), ("a.txt", "linkdir/a.txt"), ("a.txt", "sub/../../out/a.txt"),
                     ("../out/secret.txt", "got.txt"), ("linkfile.txt", "got.txt"),
                     ("linkdir/secret.txt", "got.txt"), ("a.txt", "linkfile.txt")]:
        with pytest.raises(ToolError, match="outside the workspace"):
            call(ctx, name, src=src, dst=dst)
    assert sorted(p.name for p in outside.iterdir()) == ["secret.txt"]
    assert (outside / "secret.txt").read_text() == "TOPSECRET needle\n"
    assert not (ctx.workspace / "got.txt").exists() and (ctx.workspace / "a.txt").read_text() == "mine"


def test_delete_file_and_folder(ctx):
    write(ctx, "a.txt", "a")
    write(ctx, "dir/x.txt", "x")
    (ctx.workspace / "empty").mkdir()
    assert call(ctx, "delete_file", path="a.txt") == {"path": "a.txt"}
    assert not (ctx.workspace / "a.txt").exists()
    with pytest.raises(ToolError, match="recursive=true"):
        call(ctx, "delete_file", path="dir")
    with pytest.raises(ToolError, match="recursive=true"):
        call(ctx, "delete_file", path="empty", recursive=False)
    assert (ctx.workspace / "dir/x.txt").exists()
    call(ctx, "delete_file", path="dir", recursive=True)
    assert not (ctx.workspace / "dir").exists()


def test_delete_file_refuses_missing_root_and_escapes(ctx, outside):
    with pytest.raises(ToolError, match="no such file or folder"):
        call(ctx, "delete_file", path="nope.txt")
    (ctx.workspace / "sub").mkdir()
    for root in (".", "", "sub/.."):
        with pytest.raises(ToolError, match="workspace itself"):
            call(ctx, "delete_file", path=root, recursive=True)
    symlink(ctx.workspace / "linkdir", outside)
    symlink(ctx.workspace / "linkfile.txt", outside / "secret.txt")
    for escape in ("../out/secret.txt", "../out", "linkfile.txt", "linkdir", "linkdir/secret.txt"):
        with pytest.raises(ToolError, match="outside the workspace"):
            call(ctx, "delete_file", path=escape, recursive=True)
    assert (outside / "secret.txt").read_text() == "TOPSECRET needle\n" and ctx.workspace.exists()


def test_file_info(ctx):
    write(ctx, "notes.txt", "hello\n")
    write(ctx, "pkg/mod.py", "x = 1\n")
    (ctx.workspace / "blob.zzzunknown").write_bytes(b"\x00\x01")
    info = call(ctx, "file_info", path="notes.txt")
    assert info["path"] == "notes.txt" and info["size"] == 6 and info["is_dir"] is False
    assert info["mime"] == "text/plain"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", info["modified"])
    assert call(ctx, "file_info", path="pkg/mod.py")["mime"] in ("text/x-python", "text/plain")
    assert call(ctx, "file_info", path="blob.zzzunknown")["mime"] == "application/octet-stream"
    folder = call(ctx, "file_info", path="pkg")
    assert folder["is_dir"] is True and folder["mime"] == "inode/directory"


def test_file_info_refuses_missing_and_escapes(ctx, outside):
    with pytest.raises(ToolError, match="no such file or folder"):
        call(ctx, "file_info", path="nope")
    symlink(ctx.workspace / "linkfile.txt", outside / "secret.txt")
    for escape in ("../out/secret.txt", "linkfile.txt"):
        with pytest.raises(ToolError, match="outside the workspace"):
            call(ctx, "file_info", path=escape)


def test_single_file_reads_raise_tool_error_on_bad_utf8(ctx):
    (ctx.workspace / "latin.txt").write_bytes("caf\xe9\n".encode("latin-1"))
    with pytest.raises(ToolError, match="not UTF-8"):
        call(ctx, "edit_file", path="latin.txt", old="caf", new="x")
    patch = "--- a/latin.txt\n+++ b/latin.txt\n@@ -1 +1 @@\n-caf\n+x\n"
    with pytest.raises(ToolError, match="not UTF-8"):
        call(ctx, "apply_patch", patch=patch)


def test_search_files_output_is_capped_in_total(ctx):
    write(ctx, "wide.txt", "".join(f"hit {i} " + "y" * 480 + "\n" for i in range(3000)))
    result = call(ctx, "search_files", pattern="hit", context_lines=20, max_matches=5000)
    assert result["truncated"] is True and 1 <= len(result["matches"]) < 5000
    assert len(json.dumps(result)) < 3 * MAX_OUTPUT_CHARS


def test_find_files_output_is_capped_in_total(ctx):
    for i in range(300):
        write(ctx, f"{'d' * 90}/{i:03}_{'n' * 60}.txt", "")
    result = call(ctx, "find_files", pattern="**/*.txt")
    assert result["truncated"] is True and sum(map(len, result["files"])) <= MAX_OUTPUT_CHARS


def test_glob_patterns_without_glob_translate(ctx):
    for name in ("a.py", "ab.py", "d/x1.py", "d/e/x2.py", "d/e/y.txt", ".hid/z.py"):
        write(ctx, name, "x")
    find = lambda pat, path=".": call(ctx, "find_files", pattern=pat, path=path)["files"]  # noqa: E731
    assert find("?.py") == ["a.py"]
    assert find("d/*.py") == ["d/x1.py"]
    assert find("d/**") == ["d/e/x2.py", "d/e/y.txt", "d/x1.py"]
    assert find("**/x[12].py") == ["d/e/x2.py", "d/x1.py"]
    assert find("**/x[!1].py") == ["d/e/x2.py"]
    assert find("**/*.py") == [".hid/z.py", "a.py", "ab.py", "d/e/x2.py", "d/x1.py"]
    assert find("a.py|b") == []
