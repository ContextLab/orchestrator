"""read_file line ranges, edit_file replace_all and apply_patch: real files in a temporary workspace."""

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError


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
        "path": "f.txt", "content": "two\nthree\n", "total_lines": 5}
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
    content = call(ctx, "read_file", path="big.txt")["content"]
    assert len(content) < 21_000 and "characters omitted" in content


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
