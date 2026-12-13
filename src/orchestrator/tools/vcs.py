"""Version-control tools: git in the workspace repository and GitHub through the ``gh`` program."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .core import ToolContext, ToolError, ToolSpec, _truncate, run_process, system_program, tool_from_function
from .files import _existing_path, _readable

MAX_LOG_ENTRIES = 200
MAX_LIST_ITEMS = 100
_GIT_INSTALL = {"brew": "git", "apt": "git", "conda": "git"}
_GH_INSTALL = {"brew": "gh", "apt": "gh", "conda": "gh"}
_REMOTE_NAME = re.compile(r"[A-Za-z0-9._-]+\Z")
_REPO = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_.][A-Za-z0-9_.-]*\Z")
_STATES = ("open", "closed", "all")
_GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_PAGER": "cat", "GIT_EDITOR": "true",
            "GIT_OPTIONAL_LOCKS": "0"}
# set by a caller's own git session; any of them would point git at another repository
_GIT_UNSET = ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
              "GIT_ALTERNATE_OBJECT_DIRECTORIES")
_OMITTED = re.compile(r"\n\.\.\. \[\d+ characters omitted\] \.\.\.\n")
_GH_ENV = {"GH_PROMPT_DISABLED": "1", "GH_NO_UPDATE_NOTIFIER": "1", "NO_COLOR": "1"}


# ------------------------------------------------------------------ arguments
def _parse_args(text: str | None, allowed: dict[str, type], what: str) -> dict[str, Any]:
    """The JSON object ``text``, which may only have the keys in ``allowed`` (with those types)."""
    example = '{"message": "Fix the bug"}'
    try:
        args = json.loads(text) if text and text.strip() else {}
    except ValueError as exc:
        raise ToolError(f"args is not valid JSON ({exc}): write it as a JSON object such as "
                        f"{example}") from None
    if not isinstance(args, dict):
        raise ToolError(f"args must be a JSON object such as {example}")
    for key, value in args.items():
        if key not in allowed:
            hint = "; force pushes are not supported" if key == "force" else ""
            raise ToolError(f"{what} does not take '{key}': use only "
                            f"{', '.join(sorted(allowed)) or 'no arguments'}{hint}")
        kind = allowed[key]
        ok = isinstance(value, kind) and (kind is bool or not isinstance(value, bool))
        if value is not None and not ok:
            raise ToolError(f"'{key}' for {what} must be of type {kind.__name__}: fix the value in args")
    return {k: v for k, v in args.items() if v is not None}


def _need(args: dict[str, Any], key: str, what: str) -> Any:
    if args.get(key) in (None, "", []):
        raise ToolError(f"{what} needs '{key}': add it to args")
    return args[key]


def _paths(context: ToolContext, values: list[Any], what: str) -> list[str]:
    """Absolute, workspace-confined paths (so a name starting with ``-`` is never read as an option)."""
    out = []
    for value in values:
        if not isinstance(value, str) or not value:
            raise ToolError(f"{what}: every path must be a non-empty string: fix 'paths' in args")
        out.append(str(context.path(value)))
    return out


def _branch_name(name: Any, what: str) -> str:
    if not isinstance(name, str) or not name or name.startswith(("-", "+")) or "@{" in name:
        raise ToolError(f"{what}: '{name}' is not a valid branch name: use a plain name such as 'feature/x'")
    return name


# ------------------------------------------------------------------ git
async def _git(context: ToolContext, repo: Path, argv: list[str], what: str, stdin: str | None = None,
               ok: tuple[int, ...] = (0,)) -> str:
    program = system_program("git", **_GIT_INSTALL)
    unset = [arg for name in _GIT_UNSET for arg in ("-u", name)]
    # git must not look above the workspace for a repository (the ceiling is the workspace's parent)
    env = _GIT_ENV | {"GIT_CEILING_DIRECTORIES": str(context.workspace.resolve().parent)}
    result = await run_process(["/usr/bin/env", *unset, program, "-c", "protocol.ext.allow=never",
                                "--no-pager", *argv], repo, context.shell_timeout, stdin=stdin, env=env)
    if result["timed_out"]:
        raise ToolError(f"{what} timed out after {context.shell_timeout:.0f}s (the fixed limit for one "
                        "command): narrow the request, or split it into smaller ones")
    if result["exit_code"] not in ok:
        detail = _truncate((result["stderr"] or result["stdout"]).strip(), 2_000) or "no output"
        raise ToolError(f"{what} failed ({detail}): check that the folder is a git repository and "
                        "that the arguments are right")
    return result["stdout"]


async def _confine(context: ToolContext, repo: Path, what: str) -> None:
    """Refuse a repository that is not inside the workspace (git searches the folders above it)."""
    root = context.workspace.resolve()
    fix = ("run `git init` in the workspace (with the shell tool) or give 'directory' in args "
           "for a folder that holds a repository")
    try:
        out = await _git(context, repo, ["rev-parse", "--show-toplevel", "--absolute-git-dir"], what)
    except ToolError as exc:
        raise ToolError(f"{what}: not a git repository inside the workspace ({exc}): {fix}") from None
    for line in out.splitlines():
        found = Path(line).resolve()
        if found != root and root not in found.parents:
            raise ToolError(f"{what}: not a git repository inside the workspace (the repository is at "
                            f"{found}): {fix}")


async def _has_commits(context: ToolContext, repo: Path) -> bool:
    out = await _git(context, repo, ["rev-parse", "--verify", "--quiet", "HEAD"], "git rev-parse", ok=(0, 1))
    return bool(out.strip())


async def _current_branch(context: ToolContext, repo: Path, what: str) -> str:
    out = (await _git(context, repo, ["branch", "--show-current"], what)).strip()
    if not out:
        raise ToolError(f"{what}: the repository is on a detached HEAD: give 'branch' in args")
    return out


async def _valid_branch(context: ToolContext, repo: Path, name: Any, what: str) -> str:
    name = _branch_name(name, what)
    await _git(context, repo, ["check-ref-format", "--branch", name], what)
    return name


def _parse_status(raw: str) -> dict[str, Any]:
    """Parse the output of ``git status --porcelain=v2 --branch -z``."""
    result: dict[str, Any] = {"branch": None, "upstream": None, "ahead": None, "behind": None,
                              "staged": [], "unstaged": [], "conflicted": [], "untracked": []}
    tokens = raw.split("\0")
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if not token:
            continue
        if token.startswith("# branch.head "):
            head = token.removeprefix("# branch.head ")
            result["branch"] = None if head == "(detached)" else head
        elif token.startswith("# branch.upstream "):
            result["upstream"] = token.removeprefix("# branch.upstream ")
        elif token.startswith("# branch.ab "):
            ahead, behind = token.removeprefix("# branch.ab ").split()
            result["ahead"], result["behind"] = int(ahead[1:]), int(behind[1:])
        elif token[0] in "12":
            fields = token.split(" ", 8 if token[0] == "1" else 9)
            xy = fields[1]
            entry: dict[str, Any] = {"path": fields[-1]}
            if token[0] == "2":  # a rename or copy: the original path is the next token
                entry["renamed_from"] = tokens[i]
                i += 1
            if xy[0] != ".":
                result["staged"].append(entry | {"status": xy[0]})
            if xy[1] != ".":
                result["unstaged"].append(entry | {"status": xy[1]})
        elif token[0] == "u":
            fields = token.split(" ", 10)
            result["conflicted"].append({"path": fields[-1], "status": fields[1]})
        elif token[0] == "?":
            result["untracked"].append(token[2:])
    return result


_GIT_ARGS: dict[str, dict[str, type]] = {
    "status": {}, "diff": {"paths": list, "staged": bool}, "log": {"n": int, "path": str},
    "add": {"paths": list}, "commit": {"message": str}, "branch": {"name": str},
    "checkout": {"branch": str, "create": bool}, "push": {"remote": str, "branch": str},
}


async def git(action: str, args: str = "{}", *, context: ToolContext) -> dict[str, Any]:
    """Run a git action in the workspace's repository.

    ``args`` is a JSON object text; every action also accepts ``directory`` (the repository folder
    inside the workspace, default the workspace itself). Actions and their ``args``: status (nothing)
    gives {branch, upstream, ahead, behind, staged, unstaged, conflicted, untracked}, where the change
    lists hold {path, status} (status letters as git writes them, e.g. M, A, D, R); diff (``paths``,
    ``staged``) gives {diff, truncated}; log (``n``, default 10, at most 200; ``path`` limits it to a
    file) gives
    {commits: [{hash, author, date, subject}]}; add (``paths``) gives {added}; commit (``message``)
    gives {commit, branch, subject}; branch (``name`` creates a branch, nothing lists them) gives
    {created} or {current, branches}; checkout (``branch``, ``create``) gives {branch}; push
    (``remote``, default origin, which must be a configured remote; ``branch``, default the current
    one) gives {remote, branch, output, truncated}. Force pushes are not supported. Git runs the repository's
    hooks, so this counts as a code tool."""
    if action not in _GIT_ARGS:
        raise ToolError(f"unknown git action '{action}': use one of {', '.join(_GIT_ARGS)}")
    what = f"git {action}"
    parsed = _parse_args(args, {**_GIT_ARGS[action], "directory": str}, what)
    directory = parsed.get("directory", ".")
    repo = _readable(context, _existing_path(context, directory), directory)
    if not repo.is_dir():
        raise ToolError(f"no such folder: {directory}: check the path with list_files")

    await _confine(context, repo, what)
    if action == "status":
        return _parse_status(await _git(context, repo, ["status", "--porcelain=v2", "--branch", "-z"], what))

    if action == "diff":
        argv = ["diff", "--no-ext-diff", "--no-textconv", "--no-color"]
        if parsed.get("staged"):
            argv.append("--cached")
        paths = _paths(context, parsed.get("paths", []), what)
        text = _truncate(await _git(context, repo, argv + (["--", *paths] if paths else []), what))
        return {"diff": text, "truncated": bool(_OMITTED.search(text))}

    if action == "log":
        n = parsed.get("n", 10)
        if not 1 <= n <= MAX_LOG_ENTRIES:
            raise ToolError(f"{what}: n must be between 1 and {MAX_LOG_ENTRIES}: change 'n' in args")
        limit_to = _paths(context, [parsed["path"]], what) if "path" in parsed else []
        if not await _has_commits(context, repo):
            return {"commits": []}  # a repository without a commit really has an empty log
        argv = ["log", f"-n{n}", "--no-color", "--format=%H%x1f%an%x1f%aI%x1f%s%x1e"]
        if limit_to:
            argv += ["--", *limit_to]
        commits = []
        for record in (await _git(context, repo, argv, what)).split("\x1e"):
            if record.strip():
                hash_, author, date, subject = record.strip().split("\x1f", 3)
                commits.append({"hash": hash_, "author": author, "date": date, "subject": subject})
        return {"commits": commits}

    if action == "add":
        paths = _paths(context, _need(parsed, "paths", what), what)
        await _git(context, repo, ["add", "--", *paths], what)
        return {"added": [str(Path(p).relative_to(context.workspace.resolve())) for p in paths]}

    if action == "commit":
        message = _need(parsed, "message", what)
        await _git(context, repo, ["commit", "--no-edit", "-F", "-"], what, stdin=message)
        commit = (await _git(context, repo, ["rev-parse", "HEAD"], what)).strip()
        branch = (await _git(context, repo, ["branch", "--show-current"], what)).strip() or None
        return {"commit": commit, "branch": branch, "subject": message.strip().splitlines()[0]}

    if action == "branch":
        if "name" in parsed:
            name = await _valid_branch(context, repo, parsed["name"], what)
            await _git(context, repo, ["branch", name], what)
            return {"created": name}
        out = await _git(context, repo, ["branch", "--format=%(refname:short)"], what)
        current = (await _git(context, repo, ["branch", "--show-current"], what)).strip() or None
        return {"current": current, "branches": [b for b in out.splitlines() if b]}

    if action == "checkout":
        branch = await _valid_branch(context, repo, _need(parsed, "branch", what), what)
        await _git(context, repo, ["switch", *(["--create"] if parsed.get("create") else []), branch], what)
        return {"branch": branch}

    # push
    remote = parsed.get("remote", "origin")
    known = (await _git(context, repo, ["remote"], what)).split()
    if remote not in known or not _REMOTE_NAME.match(remote):
        raise ToolError(f"{what}: '{remote}' is not a configured remote (have: "
                        f"{', '.join(known) or 'none'}): "
                        "add it with a git remote or use one of those")
    if "branch" in parsed:
        branch = await _valid_branch(context, repo, parsed["branch"], what)
    else:
        branch = await _current_branch(context, repo, what)
    listed = await _git(context, repo, ["for-each-ref", "--format=%(refname)", f"refs/heads/{branch}"], what)
    if f"refs/heads/{branch}" not in listed.split():
        raise ToolError(f"{what}: there is no local branch '{branch}': create it with branch or checkout")
    refspec = f"refs/heads/{branch}:refs/heads/{branch}"  # explicit: never a forced (+) refspec
    output = _truncate(await _git(context, repo, ["push", "--porcelain", remote, refspec], what))
    return {"remote": remote, "branch": branch, "output": output, "truncated": bool(_OMITTED.search(output))}


# ------------------------------------------------------------------ github
_ISSUE_FIELDS = "number,title,state,url,labels,author,createdAt"
_PR_FIELDS = "number,title,state,url,headRefName,baseRefName,isDraft,author,createdAt"
_GH_ARGS: dict[str, dict[str, type]] = {
    "issue_list": {"state": str, "limit": int, "search": str},
    "issue_create": {"title": str, "body": str, "labels": list},
    "issue_comment": {"number": int, "body": str},
    "issue_close": {"number": int, "comment": str},
    "pr_list": {"state": str, "limit": int},
    "pr_create": {"title": str, "body": str, "head": str, "base": str, "draft": bool},
    "pr_view": {"number": int},
}


async def _gh(context: ToolContext, argv: list[str], what: str, stdin: str | None = None) -> str:
    program = system_program("gh", **_GH_INSTALL)
    result = await run_process([program, *argv], context.workspace, context.fetch_timeout * 2, stdin=stdin,
                               env=_GH_ENV)
    if result["timed_out"]:
        raise ToolError(f"{what} timed out: check the network connection and try again")
    if result["exit_code"] != 0:
        detail = _truncate((result["stderr"] or result["stdout"]).strip(), 2_000) or "no output"
        raise ToolError(f"{what} failed ({detail}): check the repository name and that `gh auth status` "
                        "shows you logged in with access to it")
    return result["stdout"]


def _url_result(output: str, what: str) -> dict[str, Any]:
    """gh prints the URL of what it created or changed on its last line."""
    lines = output.strip().splitlines()
    url = next((ln for ln in reversed(lines) if ln.startswith("https://")), None)
    if url is None:
        raise ToolError(f"{what}: gh printed no URL ({_truncate(output.strip(), 500)}): check on GitHub "
                        "whether it went through")
    number = re.search(r"/(?:issues|pull)/(\d+)(?:[#?].*)?\Z", url)
    return {"url": url, "number": int(number.group(1)) if number else None}


async def github(action: str, repo: str, args: str = "{}", *, context: ToolContext) -> dict[str, Any]:
    """Work with issues and pull requests of a GitHub repository through the ``gh`` program.

    ``repo`` is ``owner/name``; ``gh`` uses its own login (run ``gh auth login`` once). ``args`` is a
    JSON object text. Actions and their ``args``: issue_list (``state`` open/closed/all, default open;
    ``limit``, default 30, at most 100; ``search`` text) gives {items: [{number, title, state, url,
    labels, author, createdAt}]}; issue_create (``title``, ``body``, ``labels`` list) gives {url,
    number}; issue_comment (``number``, ``body``) gives {url, number}; issue_close (``number``,
    optional ``comment``) gives {url, number}; pr_list (``state``, ``limit``) gives {items: [{number,
    title, state, url, headRefName, baseRefName, isDraft, author, createdAt}]}; pr_create (``title``,
    ``body``, ``head`` branch, optional ``base`` and ``draft``) gives {url, number}; pr_view
    (``number``) gives the pull request's {number, title, state, url, body, headRefName, baseRefName,
    isDraft, mergeable, author}. Posting changes GitHub, so this counts as a code tool."""
    if action not in _GH_ARGS:
        raise ToolError(f"unknown github action '{action}': use one of {', '.join(_GH_ARGS)}")
    if not _REPO.match(repo):
        raise ToolError(f"repo '{repo}' is not of the form owner/name: "
                        "write it such as 'octocat/hello-world'")
    what = f"github {action}"
    parsed = _parse_args(args, _GH_ARGS[action], what)
    base = ["--repo", repo]

    def state() -> str:
        value = parsed.get("state", "open")
        if value not in _STATES:
            raise ToolError(f"{what}: state must be one of {', '.join(_STATES)}: fix 'state' in args")
        return value

    def limit() -> str:
        value = parsed.get("limit", 30)
        if not 1 <= value <= MAX_LIST_ITEMS:
            raise ToolError(f"{what}: limit must be between 1 and {MAX_LIST_ITEMS}: fix 'limit' in args")
        return str(value)

    if action in ("issue_list", "pr_list"):
        kind, fields = ("issue", _ISSUE_FIELDS) if action == "issue_list" else ("pr", _PR_FIELDS)
        argv = [kind, "list", *base, "--state", state(), "--limit", limit(), "--json", fields]
        if "search" in parsed:
            argv.append(f"--search={parsed['search']}")
        return {"items": json.loads(await _gh(context, argv, what) or "[]")}

    if action == "issue_create":
        labels = parsed.get("labels", [])
        if not all(isinstance(label, str) and label and not label.startswith("-") for label in labels):
            raise ToolError(f"{what}: labels must be non-empty names not starting with '-': fix 'labels'")
        argv = ["issue", "create", *base, f"--title={_need(parsed, 'title', what)}", "--body-file", "-"]
        argv += [f"--label={label}" for label in labels]
        return _url_result(await _gh(context, argv, what, stdin=parsed.get("body", "")), what)

    if action == "issue_comment":
        number = _need(parsed, "number", what)
        argv = ["issue", "comment", str(number), *base, "--body-file", "-"]
        return _url_result(await _gh(context, argv, what, stdin=_need(parsed, "body", what)), what)

    if action == "issue_close":
        number = _need(parsed, "number", what)
        argv = ["issue", "close", str(number), *base]
        if "comment" in parsed:
            argv.append(f"--comment={parsed['comment']}")
        await _gh(context, argv, what)
        return {"url": f"https://github.com/{repo}/issues/{number}", "number": number}

    if action == "pr_create":
        head = _branch_name(_need(parsed, "head", what), what)
        argv = ["pr", "create", *base, f"--title={_need(parsed, 'title', what)}", "--body-file", "-",
                f"--head={head}"]
        if "base" in parsed:
            argv.append(f"--base={_branch_name(parsed['base'], what)}")
        if parsed.get("draft"):
            argv.append("--draft")
        return _url_result(await _gh(context, argv, what, stdin=parsed.get("body", "")), what)

    number = _need(parsed, "number", what)  # pr_view
    fields = "number,title,state,url,body,headRefName,baseRefName,isDraft,mergeable,author"
    view = json.loads(await _gh(context, ["pr", "view", str(number), *base, "--json", fields], what))
    view["body"] = _truncate(view.get("body") or "")
    return view


TOOLS: list[ToolSpec] = [tool_from_function(fn.__name__, fn) for fn in (git, github)]
CODE: set[str] = {"git", "github"}  # git runs repository hooks; gh posts to GitHub


# what the tools need: optional libraries (the extras of pyproject.toml, imported with lazy_import)
# and programs that must be installed (found with system_program); tests/test_docs.py checks them
PROGRAMS: dict[str, tuple[str, ...]] = {
    "git": ("git",),
    "github": ("gh",),
}
