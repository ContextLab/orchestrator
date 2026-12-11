"""VCS tools, run for real: git on repositories in tmp_path, and live tests that push a branch to and
open an issue in a throwaway GitHub repository named by ORCHESTRATOR_TEST_REPO."""

import asyncio
import json
import os
import shutil
import subprocess
import uuid

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError


def call(ctx: ToolContext, name: str, **args):
    return asyncio.run(BUILTIN_TOOLS[name].fn(ctx, **args))


def git(ctx: ToolContext, action: str, **args):
    out = call(ctx, "git", action=action, args=json.dumps(args))
    print(action, args, "->", out)
    return out


def sh(cwd, *argv):
    return subprocess.run(argv, cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def ctx(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    ws = tmp_path / "ws"
    ws.mkdir()
    sh(ws, "git", "init", "-q", "-b", "main")
    sh(ws, "git", "config", "user.name", "Test User")
    sh(ws, "git", "config", "user.email", "test@example.com")
    sh(ws, "git", "config", "commit.gpgsign", "false")
    return ToolContext(ws)


def test_registered_and_code_tools():
    assert {"git", "github"} <= set(BUILTIN_TOOLS)
    assert {"git", "github"} <= CODE_TOOLS


def test_status_commit_log_flow(ctx):
    empty = git(ctx, "status")
    assert empty["branch"] == "main" and empty["untracked"] == [] and empty["staged"] == []
    assert git(ctx, "log")["commits"] == []  # no commits yet is a true empty answer
    (ctx.workspace / "a.txt").write_text("one\n")
    (ctx.workspace / "b.txt").write_text("two\n")
    st = git(ctx, "status")
    assert sorted(st["untracked"]) == ["a.txt", "b.txt"]
    assert git(ctx, "add", paths=["a.txt"])["added"] == ["a.txt"]
    st = git(ctx, "status")
    assert st["staged"] == [{"path": "a.txt", "status": "A"}] and st["untracked"] == ["b.txt"]
    assert "+one" in git(ctx, "diff", staged=True)["diff"]
    done = git(ctx, "commit", message="Add a\n\nbody line")
    assert done["subject"] == "Add a" and done["branch"] == "main" and len(done["commit"]) == 40
    (ctx.workspace / "a.txt").write_text("one\nchanged\n")
    st = git(ctx, "status")
    assert st["unstaged"] == [{"path": "a.txt", "status": "M"}]
    assert "+changed" in git(ctx, "diff", paths=["a.txt"])["diff"]
    commits = git(ctx, "log", n=5)["commits"]
    assert [c["subject"] for c in commits] == ["Add a"]
    assert commits[0]["hash"] == done["commit"] and commits[0]["author"] == "Test User"
    assert git(ctx, "log", path="b.txt")["commits"] == []


def test_message_is_never_run_by_a_shell(ctx):
    (ctx.workspace / "a.txt").write_text("x\n")
    git(ctx, "add", paths=["a.txt"])
    message = "$(touch pwned) `touch pwned2`; touch pwned3"
    git(ctx, "commit", message=message)
    assert git(ctx, "log")["commits"][0]["subject"] == message
    assert not [p for p in ctx.workspace.iterdir() if p.name.startswith("pwned")]


def test_rename_is_reported(ctx):
    (ctx.workspace / "old.txt").write_text("content that is long enough to detect a rename\n" * 5)
    git(ctx, "add", paths=["old.txt"])
    git(ctx, "commit", message="old")
    sh(ctx.workspace, "git", "mv", "old.txt", "new.txt")
    st = git(ctx, "status")
    assert st["staged"] == [{"path": "new.txt", "renamed_from": "old.txt", "status": "R"}]


def test_branch_and_checkout(ctx):
    (ctx.workspace / "a.txt").write_text("x\n")
    git(ctx, "add", paths=["a.txt"])
    git(ctx, "commit", message="first")
    assert git(ctx, "branch") == {"current": "main", "branches": ["main"]}
    assert git(ctx, "branch", name="feature/x") == {"created": "feature/x"}
    assert git(ctx, "checkout", branch="feature/x") == {"branch": "feature/x"}
    assert git(ctx, "checkout", branch="topic", create=True) == {"branch": "topic"}
    out = git(ctx, "branch")
    assert out["current"] == "topic" and sorted(out["branches"]) == ["feature/x", "main", "topic"]
    assert git(ctx, "status")["branch"] == "topic"


def test_confined_subdirectory_repository(ctx):
    sub = ctx.workspace / "sub"
    sub.mkdir()
    sh(sub, "git", "init", "-q", "-b", "dev")
    (sub / "f.txt").write_text("x\n")
    assert git(ctx, "status", directory="sub")["untracked"] == ["f.txt"]
    assert git(ctx, "status", directory="sub")["branch"] == "dev"


@pytest.mark.parametrize("action, args", [
    ("add", {"paths": ["../outside.txt"]}),
    ("add", {"paths": ["/etc/passwd"]}),
    ("diff", {"paths": ["../x"]}),
    ("log", {"path": "../x"}),
    ("status", {"directory": ".."}),
])
def test_paths_outside_the_workspace_are_refused(ctx, action, args):
    with pytest.raises(ToolError, match="outside the workspace"):
        git(ctx, action, **args)


@pytest.mark.parametrize("action, args, match", [
    ("checkout", {"branch": "--orphan"}, "not a valid branch name"),
    ("checkout", {"branch": "-b"}, "not a valid branch name"),
    ("branch", {"name": "--delete"}, "not a valid branch name"),
    ("branch", {"name": "a..b"}, "failed"),
    ("push", {"remote": "--upload-pack=touch x"}, "not a configured remote"),
    ("push", {"remote": "ext::sh -c touch% x"}, "not a configured remote"),
    ("push", {"remote": "origin", "force": True}, "force pushes are not supported"),
    ("add", {"paths": []}, "needs 'paths'"),
    ("commit", {"message": ""}, "needs 'message'"),
    ("commit", {"message": "x"}, "failed"),  # nothing staged
    ("log", {"n": 0}, "between 1 and 200"),
    ("status", {"bogus": 1}, "does not take 'bogus'"),
    ("log", {"n": "5"}, "must be of type int"),
])
def test_bad_arguments_are_refused(ctx, action, args, match):
    (ctx.workspace / "a.txt").write_text("x\n")
    with pytest.raises(ToolError, match=match):
        git(ctx, action, **args)


def test_unknown_action_and_bad_json(ctx):
    with pytest.raises(ToolError, match="unknown git action"):
        git(ctx, "reset")
    with pytest.raises(ToolError, match="not valid JSON"):
        call(ctx, "git", action="status", args="{nope")
    with pytest.raises(ToolError, match="JSON object"):
        call(ctx, "git", action="status", args="[1]")


def test_not_a_repository_says_how_to_fix(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    (tmp_path / "plain").mkdir()
    with pytest.raises(ToolError, match="git repository"):
        git(ToolContext(tmp_path / "plain"), "status")


def test_push_to_a_local_bare_remote(ctx, tmp_path):
    bare = tmp_path / "remote.git"
    sh(tmp_path, "git", "init", "-q", "--bare", str(bare))
    sh(ctx.workspace, "git", "remote", "add", "origin", str(bare))
    (ctx.workspace / "a.txt").write_text("x\n")
    git(ctx, "add", paths=["a.txt"])
    git(ctx, "commit", message="first")
    out = git(ctx, "push")
    assert out["remote"] == "origin" and out["branch"] == "main"
    assert "main" in sh(bare, "git", "branch", "--list")


def test_github_rejects_bad_repo_and_actions(ctx):
    for repo in ("nope", "--help/x", "a/b/c", "a/"):
        with pytest.raises(ToolError, match="owner/name"):
            call(ctx, "github", action="issue_list", repo=repo, args="{}")
    with pytest.raises(ToolError, match="unknown github action"):
        call(ctx, "github", action="repo_delete", repo="a/b", args="{}")
    with pytest.raises(ToolError, match="needs 'title'"):
        call(ctx, "github", action="issue_create", repo="a/b", args="{}")
    with pytest.raises(ToolError, match="state must be"):
        call(ctx, "github", action="issue_list", repo="a/b", args='{"state": "weird"}')
    with pytest.raises(ToolError, match="limit must be"):
        call(ctx, "github", action="pr_list", repo="a/b", args='{"limit": 1000}')


# ---------------------------------------------------------------------------- live
def _test_repo() -> str:
    repo = os.environ.get("ORCHESTRATOR_TEST_REPO")
    if not repo:
        pytest.skip("ORCHESTRATOR_TEST_REPO is not set (a throwaway GitHub repository gh may write to)")
    if shutil.which("gh") is None:
        pytest.skip("gh is not installed")
    return repo


@pytest.mark.live
def test_github_issue_roundtrip_live(ctx):
    repo = _test_repo()
    tag = uuid.uuid4().hex[:8]
    number = None
    try:
        created = call(ctx, "github", action="issue_create", repo=repo,
                       args=json.dumps({"title": f"vcs test {tag}", "body": "created by the test suite"}))
        number = created["number"]
        print("created", created)
        assert created["url"].endswith(f"/issues/{number}")
        commented = call(ctx, "github", action="issue_comment", repo=repo,
                         args=json.dumps({"number": number, "body": f"comment {tag}"}))
        assert commented["number"] == number and f"/issues/{number}#issuecomment-" in commented["url"]
        listed = call(ctx, "github", action="issue_list", repo=repo, args=json.dumps({"state": "open"}))
        print("listed", listed)
        mine = [i for i in listed["items"] if i["number"] == number]
        assert mine and mine[0]["title"] == f"vcs test {tag}" and mine[0]["state"] == "OPEN"
    finally:
        if number is not None:
            closed = call(ctx, "github", action="issue_close", repo=repo, args=json.dumps({"number": number}))
            print("closed", closed)
    after = call(ctx, "github", action="issue_list", repo=repo, args=json.dumps({"state": "closed"}))
    assert any(i["number"] == number and i["state"] == "CLOSED" for i in after["items"])


@pytest.mark.live
def test_push_branch_live_and_cleanup(ctx):
    repo = _test_repo()
    branch = f"vcs-test-{uuid.uuid4().hex[:8]}"
    url = f"https://github.com/{repo}.git"
    sh(ctx.workspace, "git", "remote", "add", "origin", url)
    sh(ctx.workspace, "git", "config", "credential.helper", "")
    sh(ctx.workspace, "git", "config", "--add", "credential.helper", "!gh auth git-credential")
    (ctx.workspace / "a.txt").write_text("live push test\n")
    git(ctx, "add", paths=["a.txt"])
    git(ctx, "commit", message="vcs test commit")
    git(ctx, "checkout", branch=branch, create=True)
    try:
        out = git(ctx, "push")
        assert out["branch"] == branch
        heads = subprocess.run(["gh", "api", f"repos/{repo}/git/matching-refs/heads/{branch}"],
                               capture_output=True, text=True, check=True).stdout
        assert branch in heads
    finally:
        subprocess.run(["gh", "api", "-X", "DELETE", f"repos/{repo}/git/refs/heads/{branch}"],
                       capture_output=True, text=True)
    gone = subprocess.run(["gh", "api", f"repos/{repo}/git/matching-refs/heads/{branch}"],
                          capture_output=True, text=True, check=True).stdout
    assert json.loads(gone) == []


# ---------------------------------------------------------------------------- fix round 1
def _commit_file(repo, name, text, message):
    (repo / name).write_text(text)
    sh(repo, "git", "add", name)
    sh(repo, "git", "commit", "-q", "-m", message)


def test_plus_prefixed_branch_cannot_force_push(ctx, tmp_path):
    bare = tmp_path / "remote.git"
    sh(tmp_path, "git", "init", "-q", "--bare", "-b", "main", str(bare))
    sh(ctx.workspace, "git", "remote", "add", "origin", str(bare))
    _commit_file(ctx.workspace, "a.txt", "one\n", "first")
    git(ctx, "push")
    # the remote moves on from a clone, so the workspace's main has diverged
    other = tmp_path / "other"
    sh(tmp_path, "git", "clone", "-q", str(bare), str(other))
    sh(other, "git", "config", "user.name", "Other")
    sh(other, "git", "config", "user.email", "o@example.com")
    _commit_file(other, "b.txt", "remote work\n", "remote commit")
    sh(other, "git", "push", "-q", "origin", "main")
    remote_head = sh(bare, "git", "rev-parse", "main").strip()
    _commit_file(ctx.workspace, "c.txt", "local work\n", "local commit")
    with pytest.raises(ToolError, match="failed"):  # a plain push of the diverged branch is rejected
        git(ctx, "push")
    for bad in ("+main", "+refs/heads/main", "-main"):
        with pytest.raises(ToolError, match="not a valid branch name"):
            git(ctx, "push", branch=bad)
    assert sh(bare, "git", "rev-parse", "main").strip() == remote_head
    with pytest.raises(ToolError, match="no local branch 'nope'"):
        git(ctx, "push", branch="nope")


def test_workspace_nested_in_another_repository_is_refused(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    outer = tmp_path / "outer"
    ws = outer / "ws"
    ws.mkdir(parents=True)
    sh(outer, "git", "init", "-q", "-b", "main")
    sh(outer, "git", "config", "user.name", "Outer")
    sh(outer, "git", "config", "user.email", "o@example.com")
    _commit_file(outer, "o.txt", "outer\n", "outer commit")
    (ws / "w.txt").write_text("inside\n")
    inner = ToolContext(ws)
    before = sh(outer, "git", "rev-parse", "HEAD"), sh(outer, "git", "status", "--porcelain")
    for action, args in (("status", {}), ("log", {}), ("add", {"paths": ["w.txt"]}),
                         ("commit", {"message": "nope"}), ("diff", {})):
        with pytest.raises(ToolError, match="not a git repository inside the workspace"):
            git(inner, action, **args)
    assert (sh(outer, "git", "rev-parse", "HEAD"), sh(outer, "git", "status", "--porcelain")) == before
    sh(ws, "git", "init", "-q", "-b", "inner")  # a repository in the workspace works again
    assert git(inner, "status")["branch"] == "inner"


def test_inherited_git_dir_is_ignored(ctx, tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    sh(elsewhere, "git", "init", "-q", "-b", "other")
    monkeypatch.setenv("GIT_DIR", str(elsewhere / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(elsewhere))
    assert git(ctx, "status")["branch"] == "main"


def test_large_diff_and_push_output_are_capped(ctx):
    _commit_file(ctx.workspace, "big.txt", "x\n", "first")
    (ctx.workspace / "big.txt").write_text("".join(f"line {i} of a large file\n" for i in range(5000)))
    out = git(ctx, "diff")
    assert out["truncated"] is True and len(out["diff"]) < 20_200
    assert "characters omitted" in out["diff"]
    assert git(ctx, "diff", paths=["big.txt"], staged=True)["truncated"] is False
    small = git(ctx, "diff", staged=True)
    assert small == {"diff": "", "truncated": False}


def test_issue_comment_url_gives_its_issue_number():
    from orchestrator.tools.vcs import _url_result
    out = _url_result("https://github.com/o/r/issues/5#issuecomment-123\n", "x")
    assert out == {"url": "https://github.com/o/r/issues/5#issuecomment-123", "number": 5}
    assert _url_result("https://github.com/o/r/pull/7\n", "x")["number"] == 7
