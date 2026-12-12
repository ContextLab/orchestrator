# Writing pipelines

A pipeline is a YAML file that fixes **what happens, in what order, and what each step must return**.
LLM agents do the work inside individual steps; the pipeline decides when each step runs, what it
sees, what it may use, and what counts as an acceptable result.

```yaml
name: summarize-papers
description: Summarize each paper, then write a short overview.

inputs:
  papers: list[string]                 # paths of text files in the workspace
  audience: {type: string, default: "a general reader"}

models:
  default: anthropic:claude-sonnet-5-5
  fast: anthropic:claude-haiku-5-5

steps:
  - id: summaries
    for_each: $inputs.papers           # one item at a time ...
    as: paper
    max_parallel: 4                    # ... up to four at once
    steps:
      - id: summary
        model: fast
        instruction: Read {{paper}} and summarize its main claim and evidence.
        inputs: {paper: $paper}
        tools: [read_file]
        output:
          title: string
          claim: string
          evidence: [string]

  - id: overview
    instruction: Write a one-paragraph overview of these papers for {{audience}}.
    inputs: {papers: $summaries, audience: $inputs.audience}
    output: string
    check:
      - expr: len($output) < 1500
        message: keep the overview under 1500 characters

outputs:
  overview: $overview
  titles: "[s.title for s in $summaries]"
```

Run it:

```bash
orchestrator validate summarize-papers.yaml
orchestrator run summarize-papers.yaml -i 'papers=[a.txt, b.txt]' --workspace ./papers
orchestrator run summarize-papers.yaml -i 'papers=[a.txt]' -m lmstudio:qwen/qwen4-35b-a3b   # one model for every step
```

## Top-level keys

| key | meaning |
|-|-|
| `name` | required; a short name |
| `description` | optional text |
| `inputs` | named inputs and their [types](#types); `{type: T, default: v, description: ...}` for defaults |
| `models` | aliases → `provider:model`. `default` is used by agent steps that name no model; `reviewer` is the default for review checks |
| `tools` | custom tools: `name: file.py:function` (see [Tools](#tools)) |
| `mcp` | MCP servers whose tools steps can use as `<server>.<tool>` (see [MCP servers](#mcp-servers)) |
| `steps` | the steps, run in order |
| `outputs` | named [expressions](#expressions) evaluated after the last step |

## Steps

Every step has an `id` (unique in the pipeline) and exactly one key that says what it does.

| kind key | the step... |
|-|-|
| `instruction` | **agent step**: an LLM carries out the instruction and returns a value of type `output` |
| `value` | evaluates an [expression](#expressions); no LLM |
| `function` | calls a Python function: `helpers.py:name` (relative to the pipeline file) or `package.module:name` |
| `tool` | calls one [tool](#tools) directly with `args`; no LLM |
| `for_each` | runs `steps` once per item of a list |
| `until` | repeats `steps` until a condition holds |
| `parallel` | runs the listed steps at the same time |
| `pipeline` | runs another pipeline (a file path, or YAML text produced by an earlier step) |

Any step may also have:

- `when: <expression>` — the step runs only if the expression is true; otherwise its value is `null`.
- `on_error: null` — if the step fails for any reason, its value becomes `null` and the run continues
  (the failure is recorded as a warning). The default, `on_error: fail`, stops the run. For a
  `parallel` block, the children's values become `null` too. `$errors.<id>` gives the error message
  of such a step's most recent failure, or `null` if it has not failed or has since succeeded, so a
  loop can show an agent why its last attempt failed.
- `description: ...` — free text.

A step's **value** is available to later steps as `$<id>`. Function and tool steps receive copies of
their inputs, so one step cannot change a value that other steps see.

### Agent steps

```yaml
- id: verify
  instruction: |
    Open {{source.url}} and decide whether it supports the claim "{{claim}}".
    Quote the supporting sentence exactly.
  inputs: {source: $source, claim: $claim}
  model: fast                    # alias from models:, or provider:model; default: models.default
  tools: [web_fetch]             # tools this agent may use (none by default)
  system: You are a careful fact-checker.   # added to the built-in system prompt
  output:
    supports: boolean
    quote: string?
  max_turns: 30                  # model turns with tool calls before an answer is forced
  retries: 2                     # re-asks when the answer does not match the output type
  check:                         # optional; see Checks
    - expr: not $output.supports or $output.quote
      message: a supporting quote is required when supports is true
  max_attempts: 3                # rounds of checks before the step fails
```

- **`inputs`** binds names to values: expressions (strings starting with `$`, or `=` followed by an
  expression, such as `=len($search.results)`) or literals (anything else, including numbers, lists
  and plain strings).
- **`{{name}}`** in the instruction inserts an input (`{{source.url}}`, `{{items[0]}}`). Only input
  names and field paths are allowed inside `{{ }}`, and the validator checks each one. Strings are
  inserted as-is and other values as JSON. Inputs that the instruction does not mention are appended
  to the prompt, each in its own `<input>` block. Single braces are ordinary text.
- **`output`** is the [type](#types) of the answer; the default is `string`. The answer is produced
  under this JSON schema (constrained decoding where the provider supports it), then validated. A
  mismatch is sent back to the model with the problems listed.
- How an agent step runs:
  1. The model works with its tools.
  2. It gives a final answer.
  3. The answer is validated.
  4. The checks run.
  5. If a check fails, its failures go back to the same agent, which revises its answer.
  6. If the step still fails after `max_attempts` rounds, the step fails. It never "succeeds" with
     an answer that failed.

### Checks

Checks run on an agent step's answer (`$output`) before the pipeline continues.

```yaml
check:
  - expr: len($output.sources) >= 3            # an expression; true passes
    message: find at least three sources       # what the agent is told when it fails
  - function: helpers.py:quotes_are_verbatim   # fn(output, **inputs) -> list of problems
    inputs: {pages: $fetched}
  - review:                                    # an independent reviewer agent
      instruction: |
        Approve only if every claim in the summary is supported by the paper. Summary: {{output}}
      inputs: {paper: $paper}
      model: reviewer                          # default: the 'reviewer' alias, else the step's model
      tools: [read_file]
```

- A **function check** receives the answer as its first argument, plus its `inputs` as keyword
  arguments (and the workspace path, if it has a `workspace` parameter). It returns a list of problems: empty (or `None`) means pass, a string is one problem,
  and `False` fails without detail.
- A **review check** is a separate agent with its own conversation; it never sees the author's
  reasoning. It answers `{approved, feedback}`. When it does not approve, its feedback goes back to
  the author.

### for_each

```yaml
- id: checked
  for_each: $search.sources       # any expression that gives a list
  as: source                      # name for the item (default: item); $index is its position
  max_parallel: 4                 # default 1 (sequential)
  steps: [...]
  collect: $verify                # what each iteration contributes (default: the last step's value)
```

The value of a `for_each` step is the list of collected values, in input order (even when items run
in parallel). Steps inside the body can see everything outside; steps outside see only the result.

### until (loops)

```yaml
- id: revise
  until: $review.approved          # checked after each iteration
  max_iterations: 4                # required
  on_exhausted: fail               # or `continue`: keep the last iteration's value, record a warning
  steps:
    - id: draft
      instruction: "Improve the draft. Reviewer feedback so far: {{feedback}}"
      inputs: {feedback: $previous.review.feedback}   # null on the first iteration
      output: string
    - id: review
      instruction: ...
      output: {approved: boolean, feedback: string}
  collect: $draft                  # the loop's value (default: the last step's value)
```

Inside the body, `$iteration` is the iteration number (0, 1, ...) and `$previous` holds the previous
iteration's step values by id (`null` on the first iteration).

### parallel

```yaml
- id: research
  parallel:
    - id: background
      instruction: ...
    - id: counterarguments
      instruction: ...
```

The listed steps run at the same time, so none of them can refer to another. Afterwards each one is
available by its own id (`$background`). The block's own value is an object holding every child's
value (`$research.background`).

### pipeline (sub-pipelines)

```yaml
- id: summarize
  pipeline: summarize.yaml        # relative to this file
  inputs: {text: $doc}
- id: run_generated
  pipeline: $design.yaml          # YAML text (or a mapping) produced by an earlier step
  inputs: {numbers: [1, 2, 3]}
```

The value is the sub-pipeline's `outputs`. A pipeline file is validated together with its parent, and
it cannot run itself, directly or through other files. Its own `models:` aliases are used first; the
parent's aliases fill in any it does not define, and command-line `-m` overrides apply to both.

A pipeline produced during the run (`pipeline: $expr`) is validated before it runs, and a pipeline
with problems fails the step. It may not run code on your machine: function steps, function checks,
custom tools, every tool that counts as a code tool (marked so in the table below, including `shell`,
`run_python` and `http_request`), and pipeline files that use any of these are all refused. A generated
pipeline may use only tools that are not code tools.

## Types

| written | meaning |
|-|-|
| `string`, `integer`, `number`, `boolean` | JSON scalars |
| `T?` | `T` or `null` |
| `list[T]` | a list |
| `enum[a, b, c]` | one of these strings |
| a mapping `{name: T, ...}` | an object with exactly these fields, all required |
| a one-element sequence `[T]` | a list of `T`, handy for lists of objects |
| `{type: T, description: "..."}` | `T` with a description that the model sees |
| `any` | anything (not allowed in agent outputs) |

```yaml
output:
  verdict: enum[supported, refuted, unclear]
  confidence: {type: number, description: between 0 and 1}
  sources:
    - url: string
      quote: string?
```

YAML quoting: quote a type that contains `{`, such as `"list[{url: string}]"`. Inside a flow mapping
`{...}`, also quote types that contain brackets or end in `?`, such as `{tags: 'list[string]', note:
'string?'}`, or use block style.

## Expressions

Expressions appear in `value`, `when`, `until`, `for_each`, `collect`, `outputs`, check `expr`, and in
input values that start with `$` or `=`.

- `$name` refers to a step's value or a name in scope: `$inputs`, a `for_each` item, `$index`,
  `$iteration`, `$previous`, `$output` (in checks), `$workspace` (the workspace path) and `$errors`
  (see `on_error`).
- Follow a reference with `.field` and `[index]`: `$search.sources[0].url`.
- The syntax is Python's: literals, `and`/`or`/`not`, comparisons including `in`, `+ - * / // %`,
  `a if c else b`, list and dict literals, and list comprehensions
  (`[s.url for s in $sources if s.ok]`).
- Functions: `len min max sum any all sorted round abs str int float bool list range lower upper strip
  contains startswith endswith split join unique flatten count keys values get json`.
  `contains(x, part)` and `count(x, part)` work on text (substrings) and on lists (items); the text
  functions need text, so use a field such as `$doc.content` rather than a tool's whole result. The
  validator reports a function given the wrong kind of value.
- Field access on `null` gives `null`, so `$previous.review.feedback` works on the first iteration. A
  field that does not exist is an error.
- Nothing else is available: no imports, attributes or methods.

## Tools

| tool | does |
|-|-|
| `read_file`, `write_file`, `edit_file`, `apply_patch`, `list_files`, `find_files`, `search_files`, `move_file`, `copy_file`, `delete_file`, `file_info` | files in the run's workspace (paths cannot leave it) |
| `read_file(path, start_line, end_line)` | returns `{path, content, total_lines}`; `start_line` and `end_line` (1-based, inclusive, both optional) select a range |
| `edit_file(path, old, new, replace_all)` | replaces `old` with `new`; `old` must occur exactly once unless `replace_all` is true; returns `{path, replaced}` |
| `apply_patch(patch)` | applies a unified diff (as from `git diff`) to one or more files, all or nothing: if any hunk fails to apply or a path leaves the workspace, nothing changes. `--- /dev/null` creates a file, `+++ /dev/null` deletes one. Returns `{files}` |
| `find_files(pattern, path)` | files matching a glob such as `**/*.py` under `path` (default `.`), in sorted order, skipping `.scratch`, `.git` and caches and never following symlinks out; returns `{files, truncated}` (at most 1000 paths or 20 000 characters) |
| `search_files(pattern, path, include, context_lines, names_only, max_matches)` | regex search of file contents; returns `{matches: [{file, line, text, before, after}], truncated}`. `include` is a file-name glob, `context_lines` adds surrounding lines, `names_only` gives one match per file, and at most `max_matches` (default 200) come back, within about 20 000 characters in all; `context_lines` is at most 20. Binary, non-UTF-8 and over-10 MB files are skipped |
| `move_file(src, dst)`, `copy_file(src, dst)` | move (files or folders) or copy (files) inside the workspace; `dst` must not exist and its folders are created; return `{src, dst}` |
| `delete_file(path, recursive)` | deletes a file, or a folder when `recursive` is true; returns `{path}` |
| `file_info(path)` | returns `{path, size, modified, is_dir, mime}`; `modified` is UTC ISO 8601 |
| `shell` | runs a command with `/bin/sh` in the workspace and returns `{exit_code, stdout, stderr, timed_out}` |
| `run_python` | runs Python source in the workspace (same result shape as `shell`) |
| `start_process(command, name)` | starts a shell command in the workspace in the background and returns `{name, pid}`. It runs in its own process group; its output (stdout and stderr together) is buffered by a background reader, so reading never waits. Processes are kept for the whole run (all steps share them) and are killed, with their child processes, when the run ends, whether it succeeds or fails. At most 20 at a time; a name can be used again after `stop_process`. Counts as a code tool |
| `read_process(name, max_chars)` | the output printed since the last read, oldest first: `{output, running, exit_code, more}` (`exit_code` is null while running). At most `max_chars` (default 20 000, at most 1 000 000) come back and `more` says output is left for the next read. At most 1 000 000 unread characters are kept per process; if more was printed, the oldest are dropped and the output starts with a note saying how many. When nothing is buffered yet it waits up to half a second for output |
| `write_process(name, text)` | sends `text` to the process's standard input exactly as given (end a line with `\n`): `{written}`. Fails if the process has exited or is not reading its input (10 seconds). Counts as a code tool, since a shell or REPL runs what it is sent |
| `stop_process(name)` | sends SIGTERM to the process group, SIGKILL after 3 seconds, forgets the process and returns `{exit_code}` (negative when a signal ended it) |
| `python_env(code, packages, timeout)` | runs Python source in a virtual environment with PyPI `packages` installed (`tabulate`, `pandas>=2,<3`; URLs, file paths, options such as `--index-url` and environment markers are refused): `{exit_code, stdout, stderr, timed_out}`. The environment is made with `uv` if installed, else `venv` and pip, in `.scratch/run/venv-<hash of the packages>` of the workspace and reused by later calls with the same packages. `timeout` (default 300 seconds) limits the install and the code separately; a failed install is an error. Counts as a code tool |
| `run_notebook(path, timeout)` | runs the code cells of a `.ipynb` file in order (from the notebook's folder) and stops at the first one that raises: `{cells: [{index, outputs, error}], ok}`. `cells` are the code cells that ran (`index` counts all cells from 0), `outputs` are text (each cut at 2 000 characters, all at 20 000) and `error` is `Name: message` or null; `ok` is false if a cell raised. The file is not changed. `timeout` (default 600 seconds) limits the whole run. Needs the `notebooks` extra. Counts as a code tool |
| `run_tests(path, args)` | runs pytest on a file or folder (default `.`) and returns `{passed, failed, errors, skipped, failures: [{test, message}]}`; `errors` includes collection and fixture errors, and `failures` lists up to 50 failed and errored tests with messages cut at 1 000 characters. `args` are extra pytest options from a fixed list, written in full: `-q`, `-v`, `-x`, `-s`, `-l` (and clusters of these such as `-qx`), `-k EXPR`, `-m EXPR` (also `-kEXPR`), `--maxfail N`, `-r CHARS`, `--tb auto|long|short|line|native|no`, `--durations N`, `--lf`, `--ff`, `--co`, `--collect-only`, `--sw`, `--stepwise`, `--no-header` and `-p no:cacheprovider`. Any other option (including abbreviations of them) is refused with the list of allowed ones, because options can load plugins, write files or point pytest outside the workspace. Every other argument is a test path or node id (`tests/test_a.py::test_b`) and must stay in the workspace; arguments starting with `@` (pytest reads more arguments from such a file) are refused, and so are `-k`/`-m` values starting with `@` or `-`. The tool pins pytest to the workspace: the root folder is the workspace, the configuration file is the workspace's own `pytest.ini`, `pyproject.toml`, `tox.ini` or `setup.cfg` (an empty one if it has none, so a file in a parent folder is never used), the config's `addopts` and the `PYTEST_ADDOPTS` variable are emptied (they could add refused options), and pytest's cache (`--lf`, `--ff`, `--sw`) is kept in `<workspace>/.pytest_cache`. The step's shell timeout applies; pytest producing no results (a test path that does not exist, say) is an error. Needs pytest (the `build` extra). Counts as a code tool |
| `lint(path)` | runs ruff on a file or folder (default `.`; `.scratch` is skipped) with the project's ruff configuration: `{issues: [{file, line, code, message}], truncated}`; `file` is relative to the workspace, a file that does not parse gives the code `syntax-error`, and at most 1 000 issues come back. Needs ruff. Counts as a code tool |
| `git(action, args)` | runs a git action in the workspace's repository; `args` is a JSON object text and every action also takes an optional `directory` (the repository folder inside the workspace, default the workspace). Actions: `status` gives `{branch, upstream, ahead, behind, staged, unstaged, conflicted, untracked}` (changes are `{path, status}`, plus `renamed_from` for renames; `branch` is null on a detached HEAD); `diff` (`paths`, `staged`) gives `{diff, truncated}` (capped at 20 000 characters); `log` (`n`, default 10, at most 200; `path`) gives `{commits: [{hash, author, date, subject}]}` (empty for a repository without commits); `add` (`paths`) gives `{added}`; `commit` (`message`, passed on standard input, never through a shell) gives `{commit, branch, subject}`; `branch` (`name` creates, nothing lists) gives `{created}` or `{current, branches}`; `checkout` (`branch`, `create`) gives `{branch}`; `push` (`remote`, default `origin`, which must be a configured remote; `branch`, default the current one) gives `{remote, branch, output, truncated}`; the push is an explicit `refs/heads/<branch>:refs/heads/<branch>` refspec, so a branch name starting with `+` or `-` is refused. The repository must lie inside the workspace (git never searches above it, and `GIT_DIR` and similar variables are ignored). Every path stays in the workspace, branch names starting with `-` are refused, unknown `args` keys are refused, and force pushes are not supported. Needs git. Counts as a code tool (git runs the repository's hooks) |
| `github(action, repo, args)` | issues and pull requests of the GitHub repository `repo` (`owner/name`) through the `gh` program and its own login (`gh auth login`); `args` is a JSON object text. Actions: `issue_list` (`state` open/closed/all, `limit` up to 100, `search`) and `pr_list` (`state`, `limit`) give `{items: [{number, title, state, url, ...}]}`; `issue_create` (`title`, `body`, `labels`), `issue_comment` (`number`, `body`), `issue_close` (`number`, `comment`) and `pr_create` (`title`, `body`, `head`, `base`, `draft`) give `{url, number}`; `pr_view` (`number`) gives `{number, title, state, url, body, headRefName, baseRefName, isDraft, mergeable, author}`. Needs `gh`. Counts as a code tool (it posts to GitHub) |
| `web_search` | DuckDuckGo search: `{results: [{title, url, snippet}]}` |
| `web_fetch(url, format)` | fetches a URL and returns `{url, status, title, text}`. `format` is `text` (readable text, the default), `markdown` or `html` (the page's source); `text` is capped at 40 000 characters (longer than the usual 20 000) |
| `download_file(url, path, max_mb)` | streams a URL to a workspace file (replacing it): `{path, bytes, content_type}`. It stops, deletes the partial file and fails once the file is over `max_mb` megabytes (default 200); a `Content-Length` over the cap fails before any data is fetched. A 4xx or 5xx status is an error. The fetch timeout limits each connect and read, not the whole transfer |
| `http_request(method, url, headers, json, body)` | sends an HTTP request: `{status, headers, json, text}`. `headers` and `json` are JSON text; give only one of `json` and `body`. A header value may contain `$NAME` (or `${NAME}`), replaced by the environment variable `NAME` (an error if it is not set), so keys stay out of pipelines. The value is hidden as `[redacted:NAME]` in `events.jsonl`, in the response (a server may echo it) and in error messages, whatever the variable is called. A value with a control character (a trailing newline, say) is refused. Redirects are followed by hand: when one changes scheme, host or port, the headers filled from the environment (and `Authorization`) are dropped and the request goes on without them. 4xx and 5xx statuses are returned, not raised. The body is `json` when it is JSON of under 20 000 characters, else `text` (capped at 20 000); the other one is null. Counts as a code tool, since any environment variable can be sent anywhere |
| `browser(action, url, selector, text, output)` | one headless Chromium for the whole run, closed when the run ends, so pages built by JavaScript can be read: `{url, title, text, screenshot}`. `action` is `open` (go to `url`), `click` (CSS `selector`), `type` (`text` into the field `selector`), `text` (the visible text of the page or of `selector`, capped at 20 000 characters) or `screenshot` (a PNG saved to `output`); a `url` with any action opens that page first. `text` and `screenshot` are null when not asked for. The fetch timeout limits each page load and action. Some sites refuse headless browsers. Needs the `browser` extra and `playwright install chromium` |
| `weather(place, days)` | daily forecast from Open-Meteo (no key): `{place, latitude, longitude, days: [{date, high_c, low_c, precip_probability, precip_mm, summary}]}`. `place` is a name, optionally with a region (`Boston, MA`, `Boston, England`); the best-known match is used unless the region picks another. `days` is 1 to 16 (default 3); `precip_probability` is a percent and may be null |
| `stock_quote(symbol)` | latest price from Yahoo Finance's public chart endpoint (no key; unofficial, so it may change or rate limit, and prices may be delayed): `{symbol, price, currency, time, source}` with `time` in UTC |
| `news_headlines(feeds, query, limit)` | headlines, newest first, from RSS or Atom feeds (default: BBC News, NPR and The Guardian world news): `{items: [{title, link, published, source}]}`. `query` keeps titles containing it (any case); `limit` is 1 to 100 (default 20). A feed that fails is skipped while another works. Needs the `research` extra |
| `wikipedia(title, search, language)` | exactly one of `title` (the page's introduction before its first heading: `{title, url, extract, results}` with `results` null) or `search` (up to 10 pages: `results: [{title, url, description}]`, empty when nothing matches, with the other fields null). `language` is a Wikipedia code (default `en`) |
| `arxiv_search(query, max_results, sort)` | searches arXiv: `{papers: [{id, title, authors, published, summary, pdf_url}], truncated}`. `query` is one phrase, or several joined with `OR` or commas (`"sparse autoencoder" OR "sparse autoencoders"`); each is searched as an exact phrase in any field and a paper matching any is returned. `sort` is `relevance` (default; the order to keep when you take the first few) or `date` (newest first); `max_results` is 1 to 50 (default 20). `id` has no version (`1706.03762`), `summary` is the first 500 characters of the abstract, and `truncated` says papers were left out to fit 20 000 characters. Calls are spaced three seconds apart, one at a time, as arXiv asks. No papers is an empty list. Needs the `research` extra |
| `semantic_scholar_search(query, limit)` | searches Semantic Scholar, best match first: `{papers: [{paper_id, title, year, authors, venue, citation_count, doi}], truncated}`; `limit` is 1 to 100 (default 20). `doi` is the arXiv DOI for a paper only on arXiv, null when there is none. The public API needs no key but is shared and often answers 429: a call is tried up to 4 times, waiting 2, 4 and 8 s (or the `Retry-After` it names, if at most 10 s), and if it still refuses the error says so (HTTP 429): retry later, or set the environment variable `SEMANTIC_SCHOLAR_API_KEY` to a free key, which is sent only to Semantic Scholar (no redirects are followed) |
| `fetch_paper(id_or_doi, first_page, last_page)` | the text of a paper: `{title, source_url, pages, text, truncated}`. `id_or_doi` is an arXiv id (`1706.03762`, `arXiv:1706.03762v2`, an arxiv.org URL) or a DOI (`10.7554/eLife.12345`, a doi.org URL; the arXiv DOI `10.48550/arXiv.…` counts as an arXiv id). An arXiv paper comes from arXiv; a DOI's from an open-access PDF that Crossref or Semantic Scholar points to, and a paywalled paper is an error. The PDF is downloaded (at most 50 MB), read with `read_pdf` and deleted. `pages` is the page count; `text` covers `first_page` to `last_page` (default the whole paper) and is capped at 20 000 characters, so `truncated` says to ask for a later page range |
| `check_citation(title, authors, year)` | checks that a citation is a real paper, in Crossref and, if nothing there is close enough, Semantic Scholar: `{found, match: {title, doi, year, authors} or null, score}`. `score` (0 to 1) is the best candidate's similarity to the citation: 0.6 title similarity (`difflib` ratio on lowercase letters and digits), 0.25 the share of the given authors whose family name the paper has (`Vaswani, A.` and `Ashish Vaswani` both give `vaswani`) and 0.15 year agreement (full credit if equal, half if one year apart, as for a preprint); a part not given, or not known for the paper, is left out and the rest scaled up. `found` is `score >= 0.8`; `match` is then the paper, otherwise null, and `score` is still the closest candidate's. A wrong year or author lowers the score (a wrong year alone gives 0.85, wrong authors alone 0.75), so judge by the score when the citation has them. A lookup that cannot finish (rate limit, outage) is an error, never "not found" |
| `dataset_search(query, source, limit)` | searches datasets on the Hugging Face Hub (`source` is `huggingface`, the only one), most downloaded first: `{datasets: [{id, downloads, likes, tags, last_modified}], truncated}`; `limit` is 1 to 100 (default 20). The ids go to `download_dataset`. Needs the `hf` extra |
| `download_dataset(id, source, split, path, config, max_mb)` | downloads a Hub dataset as Parquet files into the workspace folder `path` (default `dataset`), one per split (`train.parquet` ...) or only `split`: `{path, rows, files}` with `rows` the total rows written and `files` the files (read them with `read_table`). `config` picks a configuration for datasets that have several (the error lists them). `id` must be the Hub's `org/name`. The dataset's own files are downloaded at the revision just checked into a scratch folder in the workspace (deleted afterwards) and loaded from there, so a same-named local folder is never used; a dataset whose card names a `data_dir` or `data_files` outside the dataset (a URL, an absolute path, `~`, `..`) is refused, and the files `datasets` actually resolves are checked to lie inside the downloaded folder before any is read. A dataset whose files total over `max_mb` megabytes (default 500) is refused before anything is downloaded, and the bytes on disk are checked during the download and for the Parquet output. The whole job is limited to 20 times the fetch timeout (10 minutes by default), checked between files, so one very large file can overrun it. Loading scripts are never run: the `hf` extra requires `datasets` 4 or later, which does not support them, and the tool refuses an older one; a script in the repo is just a file. `HF_TOKEN` from the environment is used for private or gated datasets. Needs the `hf` extra |
| `hf_download(repo_id, kind, filename, path)` | downloads a Hugging Face Hub repo, or one file of it, into the workspace: `{path, files}` with `files` relative to the workspace. `repo_id` is the Hub's `org/name`; `kind` is `model` (default), `dataset` or `space`; `filename` is one file of the repo (default all); `path` is the folder (default `hf/<org>__<name>`). The repo's current commit is looked up first and used; a repo or file over 500 MB is refused before anything is downloaded, the bytes on disk are checked during the download, and the job is limited to 20 times the fetch timeout. Nothing downloaded is loaded or run. `HF_TOKEN` from the environment is used for private or gated repos. Needs the `hf` extra |
| `hf_run_model(task, model, inputs, options)` | runs a `transformers` pipeline on this computer (Apple GPU if there is one, else CPU): `{outputs}`, whatever the pipeline returns as JSON (`sentiment-analysis` gives `[{label, score}]`). `inputs` is JSON text (a string, list or object; text that is not JSON is used as is) and `options` a JSON object of call options (`{"top_k": 3}`). `model` is the Hub's `org/name` (or an older id without an organization). The model is loaded at its current commit from `.safetensors` weights only and remote code is never trusted, so a model with only pickle weights (`.bin`) is refused (loading those can run code). `options` may only be sampling and output options (`top_k`, `top_p`, `temperature`, `do_sample`, `num_beams`, `max_new_tokens`, `min_new_tokens`, `max_length`, `num_return_sequences`, `truncation`, `padding`, `batch_size`, `return_all_scores`, `function_to_apply`, `return_full_text`) with plain values. Counts as a code tool, because a pipeline runs a model on the inputs it is given (image and audio pipelines read files and fetch URLs). Weights over 2000 MB are refused; output over 20000 characters is refused; the call is limited to 20 times the fetch timeout. First use downloads the model into the Hugging Face cache. Needs the `hf` extra |
| `hf_bucket(action, bucket, path, local, max_bytes)` | uses a Hub bucket (`hf://buckets/<bucket>/<path>`; `bucket` is `org/name`, `path` stays inside it, no `..`). `action` is `list` (`{files: [{name, type, size}], truncated}`), `read` (text of the file, at most `max_bytes` bytes, default 1000000: `{text, bytes_read, truncated}`, `text` cut to 20000 characters), `download` (to the workspace file `local`: `{path, bytes_read}`) or `upload` (workspace file `local` to the bucket file `path`, replacing it: `{path, bytes_read}`). Files over 500 MB are refused. Uses `HF_TOKEN` from the environment only (needed for `upload` and private buckets). Counts as a code tool, because `upload` can send workspace files to your Hugging Face account. Needs the `hf` extra |
| `ask_model(prompt, model, system)` | asks a language model one question: `{text, model}`. `model` is `provider:model` from the pipeline's provider configuration; the default is the model of the agent step calling the tool (outside an agent step, `model` is required). The model sees only `prompt` and `system` and has no tools; `text` is cut to 20000 characters. May cost money on a paid provider |
| `embed_index(paths, index, model)` | indexes workspace text files or folders by meaning: `{chunks, index}`. Files are cut into chunks of up to 1000 characters (whole paragraphs where they fit); in a folder, hidden, binary and over-5 MB files are skipped; up to 10000 chunks. `index` (default `default`) names the index, stored under `.scratch/run/embeddings/<index>` and replaced when indexed again. `model` is a sentence-transformers model (default `sentence-transformers/all-MiniLM-L6-v2`), loaded like `hf_run_model`'s: safetensors only, no remote code. Needs the `embeddings` extra |
| `embed_search(query, index, k)` | the passages of an index closest in meaning to `query`: `{hits: [{path, chunk, score}]}`, best first, up to `k` (1 to 50, default 5); `score` is the cosine similarity. Needs the `embeddings` extra |
| `view_image` | shows a workspace image to the step's model (it arrives after the tool result) and returns `{path, width, height, attached}` with the original size; images over 1568 px on the long side are scaled down first. The model must accept images (see [Models](models.md#images)) |
| `image_edit(path, output, resize, crop, rotate, format)` | edits an image with Pillow: `{output, width, height}`. Edits apply in the order `crop` `[left, top, right, bottom]` (inside the image), `resize` `[width, height]` (exact size), `rotate` degrees counter-clockwise (the canvas grows to fit). The format comes from the `output` extension, or from `format`, which wins. `output` may equal `path`, which replaces the file in place. Images over Pillow's pixel limit (about 89 million) are refused, never decoded |
| `ocr(path, language)` | reads the text in an image with Tesseract: `{text}` (`""` when there is none). `language` is a Tesseract code such as `eng`, or several joined with `+`. Needs the `tesseract` program (`brew install tesseract`, `apt-get install -y tesseract-ocr`) |
| `generate_image(prompt, output, model, size)` | makes an image from a prompt and saves it to `output` (format from its extension): `{output, model}`. Sends the prompt to an outside service and may cost money. With no `model`, `HF_TOKEN` selects Hugging Face Inference (`black-forest-labs/FLUX.1-schnell`) and otherwise `OPENAI_API_KEY` selects OpenAI (`gpt-image-2`); name a Hugging Face model as `owner/name` or an OpenAI one as `openai:<model>`. `size` is `<width>x<height>` (default `1024x1024`) |
| `transcribe(path, model, language)` | writes down the speech in an audio or video file with faster-whisper on this computer: `{text, segments: [{start, end, text}], truncated}`. `model` is a faster-whisper size (`tiny`, `base` (default), `small`, `medium`, `large-v3`, `turbo` ...) or a Hub model id `owner/name` in CTranslate2 format; the files are downloaded into the Hugging Face cache on first use (no code from the repository is run). `language` is a code such as `en` (default: detected). The sound is decoded with the same media-container allowlist as the ffmpeg tools (a playlist or concat list is refused), and audio over 2 hours is refused. The text is cut to 8000 characters and `truncated` says so (cut the clip shorter with `video_edit`). Silence gives `""`. Needs the `audio` extra |
| `video_frames(path, output_dir, every_seconds, times, max_frames)` | saves frames of a video as PNG files `frame_0001.png` ... in `output_dir`: `{frames}`, the paths in order. Choose them with `every_seconds` or with `times` (seconds); with neither, `max_frames` frames are spread over the video. More frames than `max_frames` (at most 64, default 32) is an error, never a silent cut. Frames wider than 4096 px are scaled down. Needs ffmpeg (`brew install ffmpeg`, `apt-get install -y ffmpeg`) |
| `video_edit(action, path, output, start, end, paths)` | `trim` (the part from `start` to `end` seconds, either may be left out), `extract_audio` (output `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.opus` or `.aac`) or `concat` (`path` then each of `paths`, at most 16 clips; sizes are matched to the first clip and sound is kept only if every clip has it): `{output, duration}`. A video output is `.mp4`, `.mkv`, `.webm`, `.mov` or `.avi`. Inputs must be media files in the workspace; playlists, `ffconcat` lists and SDP files are refused, and ffmpeg only reads `file:` paths, so a file name can never name a protocol. Output stops at 500 MB. Needs ffmpeg |
| `describe_video(path, question, frames)` | shows `frames` frames (1 to 16, default 8) evenly spread over a video, with their times, to the model of the calling agent step, and returns its reply: `{answer}`. The frames are sent with the question alone in a fresh conversation (not through the step's own history), so the answer comes back as the tool result; the model must accept images (see [Models](models.md#images)). Reads no sound (use `transcribe`). May cost money on a paid provider. Needs ffmpeg |
| `generate_video(prompt, output, model, seconds)` | makes a short video from a prompt with a hosted Hugging Face Inference model and saves it to `output` (`.mp4`, `.mkv`, `.webm`, `.mov` or `.avi`): `{output, model}` (the local option adds `revision`). Needs `HF_TOKEN` in the environment for the hosted path; takes minutes and may cost money (an account out of credits gets HTTP 402, reported as an error). `model` is `owner/name` (default `Wan-AI/Wan2.2-TI2V-5B`); `seconds` is above 0 and at most 10, and a provider may round it. The result must be a media file ffmpeg can read. Needs the `video` extra. **Local option:** `model="local"` (or `Wan-AI/Wan2.2-TI2V-5B-Diffusers`) runs Wan 2.2 5B on this computer instead and sends nothing out except the model download; `model` left out always means the hosted path, never local. It is 832x480 at 24 fps, 25 steps; `seconds` becomes the nearest frame count of the form 4k+1 (2 s is 49 frames) and may be at most 5. On an M2 Max a 2 s clip took about 10 minutes (about 35 s of that loading) and peaked at about 31 GB of memory; the weights are a one-time 32 GiB download (not counted in the time limit); a local call may run up to 30 min, whatever the step's shell timeout. Refused up front, with the fix in the message: no GPU (needs Apple MPS or CUDA), or too little free memory (36 GB on a Mac, where memory is shared; 24 GB of free GPU memory on CUDA, an estimate not yet tried; unload a model in LM Studio or Ollama first). The model is pinned to one reviewed commit (returned as `revision`), loaded from safetensors only, and no code from the repository runs; a folder named like the repo in the working directory is refused. The pipeline is freed after each call, not cached. Needs the `video-local` extra (diffusers, torch, PyAV) |
| `serial_port(action, port, baudrate, data, timeout)` | talks to a serial port with pyserial: `list` gives `{ports: [{device, description, hwid}]}`; `write` sends `data`: `{written}`; `read` waits up to `timeout` seconds (0 to 60) for bytes, then returns what has arrived, at most 4096: `{data, encoding, bytes}` (nothing arriving gives `""`). `port` is `/dev/cu.*`, `/dev/tty*`, `/dev/pts/N`, `/dev/serial/by-id/...` or `COMn`; it must be a character device, so a regular file or a folder is refused and a port can never become a file write. `/dev/tty` and the terminals this program itself runs in (its stdin, stdout and stderr) are refused, and a terminal-style port's settings are restored after each call. `read` stops after `timeout` seconds in all. `data` is UTF-8 text, or `hex:` followed by hexadecimal bytes (`hex:00 ff 7e`); text that itself starts with `hex:` takes a `text:` prefix. Bytes read come back as text when they are UTF-8 (`encoding` `text`) and as hexadecimal otherwise (`hex`). `baudrate` is 50 to 4000000 (default 9600). Local only; not a code tool. Needs the `devices` extra |
| `bluetooth(action, address, characteristic, data, seconds)` | Bluetooth Low Energy with bleak: `scan` listens `seconds` for devices: `{devices: [{address, name, rssi}]}` (strongest first; none in range gives `[]`); `read` reads a GATT `characteristic` of the device at `address`: `{value, encoding}`; `write` writes `data`: `{written}`; `subscribe` collects the characteristic's notifications for `seconds` (at most 200): `{notifications: [{seconds, value, encoding}]}`. `address` is a MAC address (Linux, Windows) or a UUID (macOS), as `scan` shows; `characteristic` is a 16-bit (`2a00`) or 128-bit UUID. `data` and returned values use the encoding of `serial_port`. `seconds` is 0.5 to 60 for `scan` and 1 to 60 otherwise. A missing adapter, a Bluetooth that is off, or a terminal app without Bluetooth permission (macOS: System Settings, Privacy & Security, Bluetooth) is an error that says so. Local only; not a code tool. Needs the `devices` extra |
| `lsl(action, stream, type, samples, seconds)` | Lab Streaming Layer with pylsl, on the local network: `find` looks for streams for up to `seconds` (0 to 60), optionally only those with this `stream` name or `type`: `{streams: [{name, type, channels, rate, source_id}]}` (none gives `[]`); `pull` connects to the stream called `stream` (or of `type`) and collects its numeric samples for `seconds`, at most 1000: `{stream, channels, rate, samples, timestamps, truncated}` (a NaN or infinite value comes back as `null`; a stream of more than 64 channels is refused; output over 20 000 characters is cut and `truncated` says so; only samples sent after the connection arrive; a text stream is refused); `push` makes a float32 stream called `stream`, waits up to `seconds` for a receiver to connect, sends `samples` (a list of rows, one number per channel; at most 1000 rows of 64) and closes it: `{pushed, stream, channels}`. With no receiver `push` is an error, because the samples would be lost. Local only; not a code tool. Needs the `devices` extra; the pylsl wheel bundles liblsl on macOS (checked on arm64), and where it does not, the error names `brew install labstreaminglayer/tap/lsl`, `apt-get install liblsl-dev` and `conda install -c conda-forge liblsl` |
| `ask_human(question, choices)` | asks the person at the terminal and returns `{answer}`. It talks to the run's controlling terminal (`/dev/tty`), or to stdin when there is no controlling terminal but stdin is a terminal. With `choices` (distinct, non-empty texts) they are shown numbered; the person types a number or the exact text, the answer returned is the choice's text, and a wrong answer is asked again (3 tries in all, then an error). Without `choices` any non-empty text is taken. It waits up to the step's shell timeout for each question; questions asked at the same time (parallel tool calls, steps) are put one after another (a question that waits longer than the shell timeout for its turn is an error saying another question is waiting for an answer). A run with no terminal (cron, CI, a server) is an error straight away, so leave it out of unattended steps. Control characters and text-direction controls are removed from the question, and line breaks in a choice become spaces. Not a code tool |
| `notify(channel, message, subject)` | sends a message through a channel the user set up in `~/.config/orchestrator/notify.yaml` (the file named by the `ORCHESTRATOR_NOTIFY_CONFIG` environment variable instead, when set): `{sent: true, channel}`. The model picks only the channel's name, so it can send only where the user said it may; an unknown name is an error that lists the configured ones. A channel has either `webhook: {url_env: NAME}` (the message is POSTed as JSON `{"text", "subject"}`; redirects are not followed and a status of 300 or more is an error) or `smtp: {host, port, starttls, username_env, password_env, from, to}` (`starttls` defaults to true and `port` to 587, or 25 without it; port 465 (implicit TLS) is not supported and is refused; `to` is an address or a list; the subject has its line breaks removed). Secrets come from environment variables only: the webhook URL (it often holds a token) and the SMTP user name and password are named by `url_env`, `username_env` and `password_env`, and a literal `url`, `password` or `username` in the file is refused, because a secret in a file leaks through backups and git. Their values are hidden in logs and error messages. A login without `starttls` is refused unless the host is `localhost`. It sends text outside this computer but only to configured destinations; not a code tool |
| `current_time(timezone)` | the current time in an IANA time zone (default `UTC`): `{iso, timezone, unix}`, with `iso` in ISO 8601 with the zone's offset and `unix` in whole seconds. An unknown zone is an error that names `America/New_York` as an example |
| `wait(seconds)` | pauses for `seconds` (0 to 3600; negative, NaN and larger values are refused) and returns `{waited}`, the seconds actually waited. Ending the run cancels the pause at once |
| `read_pdf(path, first_page, last_page)` | text of a PDF page by page: `{pages: [{page, text}], total_pages, truncated}`. Only the requested range (1-based, inclusive; default the whole file) is read, so ask for a range of a long document; the text of all pages is capped at about 20 000 characters and `truncated` says pages were left out |
| `read_docx(path)` | text of a Word `.docx` in document order (tables as tab-separated rows): `{text, paragraphs}`; `paragraphs` counts body paragraphs. Capped at about 20 000 characters |
| `html_to_markdown(html, path)` | converts HTML text (`html`) or a workspace HTML file (`path`; give exactly one) to Markdown, dropping scripts and styles: `{markdown}` |
| `convert_document(path, to, output)` | converts a document with pandoc (`docx`, `html`, `markdown`/`md`, `latex`, `odt`, `epub`, `plain` ...; the input format comes from the extension) and writes `output`; pandoc runs with `--sandbox`; no PDF output (use `markdown_to_pdf`). Returns `{output}`. Needs pandoc. Counts as a code tool |
| `markdown_to_pdf(path, output)` | makes a PDF from Markdown with the same hardened pandoc as the PDF run report (raw LaTeX and TeX math are read as text; images load only from the workspace): `{output}`. Needs pandoc and LaTeX. Counts as a code tool |
| `read_table(path, sheet, limit)` | reads a `.csv`, `.tsv`, `.xlsx` or `.parquet` file: `{columns, rows, total_rows, truncated}`. At most `limit` rows (default 1000) come back and `total_rows` is the full count; output is capped at about 20 000 characters (cells at 500) and `truncated` says text or rows were left out. `sheet` picks an `.xlsx` sheet (default the first). CSV and TSV cells are text |
| `write_table(path, columns, rows)` | writes those four formats (replacing the file): `{path, rows}`. A cell is text, a number, true/false or null; Parquet needs one type per column |
| `compile_latex(path, engine, bibliography)` | compiles a `.tex` file to a PDF beside it with latexmk (or, without it, `engine`, then bibtex or biber, then `engine` again): `{pdf, errors: [{file, line, message}], warnings}`. `engine` is `pdflatex` (default), `xelatex` or `lualatex`; `bibliography` is `auto`, `bibtex`, `biber` or `none`. Shell escape is off and TeX may not write outside the workspace, but it can read any file you can. A compile with errors that still gives a PDF returns the errors; one without a PDF fails. Needs TeX. Counts as a code tool |
| `sql_query(sql, files, database)` | runs a DuckDB query over tables made from `.csv`, `.tsv` and `.parquet` files (each named by its file name without the extension; quote a name that is not a plain identifier) and the tables of a SQLite file `database` (read into memory, never changed): `{columns, rows, row_count, truncated}`. The query cannot read or write any other file or reach the network (DuckDB's file and network access is switched off once the tables are loaded). `row_count` is the full count; the rows are capped at about 20 000 characters (cells at 500) and `truncated` says rows or text were left out. Needs the `data` extra |
| `describe_table(path)` | summarises every column of a `.csv`, `.tsv`, `.xlsx` or `.parquet` file: `{rows, columns: [{name, kind, missing, distinct, min, max, median, lowest, highest}]}`. `distinct` lists each value with its count when a column has at most 20 different values (spelling variants such as `adelie` and `Adelie` show up here), else null; `lowest` and `highest` are the 5 smallest and largest values of a number column (a weight of 3.25 among thousands shows up there). Needs the `stats` extra |
| `json_query(expression, data, path)` | runs a JMESPath expression over JSON given as text (`data`) or as a workspace file (`path`; exactly one): `{result, truncated}`. A list result is capped at about 20 000 characters; `truncated` says items were left out. Needs the `data` extra |
| `calculate(expression)` | evaluates a maths expression exactly with SymPy (`integrate(x**2, (x, 0, 3))`, `solve(x**2 - 4, x)`, `2^10 + 3/7`): `{result, numeric}` (`result` is text, `numeric` a float when the result is a finite real number). It runs in a separate process that is stopped after 10 seconds, takes at most 500 characters, and parses the expression and allows only numbers, plain symbol names, arithmetic and a fixed list of SymPy maths functions (no text, attributes, indexing, lambdas or other names). Needs the `data` extra |
| `plot(kind, x, y, group, title, output, path, rows)` | draws a 1600 x 1000 pixel PNG from a table file (`path`) or JSON rows (`rows`: a list of objects; exactly one): `{output, points, dropped}`. `kind` is `scatter` or `line` (`x`, `y`), `bar` (one bar per `x`: its count, or the mean of `y`), `hist` or `box` (the number column `x`); `group` splits the data into series. `dropped` counts rows left out for a missing or non-numeric value, so `points + dropped` is the row count. `output` must be a `.png` file name. Needs the `plot` extra |
| `stats(test, path, columns, group, options)` | runs `describe`, `ttest` (Welch; `{"equal_var": true}` for Student), `paired_ttest`, `correlation` (`{"method": "spearman"}` for Spearman), `regression` (OLS: `{"formula": "y ~ x + C(g)"}`; formulas use column names that are plain identifiers, numbers, operators and only the functions C, I, log, exp, sqrt and log1p), `anova` (one-way) or `chi_square` on a table file: `{test, statistic, p_value, df, effect_size, n, details}`. `options` is JSON text. `effect_size` is Cohen's d, dz, r, R squared, eta squared or Cramer's V (`details` says which). Rows missing a value in the columns used are left out. Needs the `stats` extra |

### Scratchpad, memory and task list

`scratchpad` reads, appends to, writes, lists and deletes files in a folder that outlives one step
(`path` defaults to `notes.md`). `memory` gets, sets, deletes and lists string values by key, stored
as `memory.json` in the same kind of folder. `task_list` keeps a to-do list for the run (add, update,
delete, list; statuses `pending`, `in_progress`, `done`) in `.scratch/run/tasks.json`. None of them
runs code. The scope picks where the folder lives:

| scope | folder |
|-|-|
| `step` | `<workspace>/.scratch/step/<step path>/` (`/` becomes `.`, `[` becomes `-`, `]` is dropped) |
| `run` | `<workspace>/.scratch/run/` |
| `pipeline` | `<data dir>/scratch/pipeline/<pipeline name>/` |
| `global` | `<data dir>/scratch/global/<pad>/` |

The data dir is `$ORCHESTRATOR_DATA_DIR`, or `~/.local/share/orchestrator`. The `pad` argument names
a pad in `global` scope only. Paths inside a pad cannot leave it. Writes take an exclusive lock on
the pad's `.lock` file, so parallel steps and separate runs can share a pad. If another writer holds
it for 30 seconds, the tool fails with `scratchpad '<pad>' is locked by another writer`. Nothing is
deleted automatically.

Agents get only the tools their step lists. `shell` and `run_python` are not a security sandbox. They
run as you, in the workspace directory, so give them only to steps that need them, and run untrusted
pipelines in a container.

Custom tools are typed Python functions, and their docstring is the description the model sees:

```yaml
tools:
  lookup_gene: helpers.py:lookup_gene
```

```python
def lookup_gene(symbol: str, species: str | None) -> dict:
    """Look up a gene by symbol and return its description."""
    ...
```

A parameter named `workspace` receives the workspace path, and one named `context` receives the
run's `ToolContext` (`run_id`, `step_path`, `pipeline_name`, `workspace`, `data_dir`). Neither is shown
to the model. Function steps can ask for `workspace` the same way. A `TypedDict` return annotation
becomes the tool's result type, so later steps can refer to its fields; `str`, `int`, `float`, `bool`,
`list[...]` and optional returns map to the matching type, and anything else is `any`.
A parameter with a default may be left out of a tool step's `args`. Models see it as nullable and
pass `null` for it, which also means the default.

A tool name is looked up in this order: built-in tools, the pipeline's `tools:` map, a saved tool
`tools/<name>.py` beside the pipeline file, then `~/.config/orchestrator/tools/<name>.py`. A saved tool
needs no `tools:` entry: steps use it by bare name, and its file defines a function with the same name
as the file (otherwise the tool is refused, saying so). A custom tool may not take a built-in's name.
Every tool that is not built in counts as code that runs on your machine.

### Building a tool

`orchestrator tool new "<what it should do>" --name <name>` has a model write a saved tool and its
tests into `tools/` (see [the command line](cli.md#tool-new)). The function has typed parameters and
a docstring, and returns a `TypedDict`, so steps can refer to its result fields. A library outside
the standard library is imported inside the function with
`orchestrator._lazy.lazy_import(module, extra, purpose)`, which installs orchestrator's optional
`extra` when allowed. `orchestrator tool list` shows the tools a pipeline in the current folder can
use by name.

### MCP servers

A pipeline can use the tools of [MCP](https://modelcontextprotocol.io) servers. List each server under
`mcp:`, either as a command to start (it talks over stdin and stdout) or as the URL of a running server
(streamable HTTP). A server's tools are named `<server>.<tool>`, and steps use them like any other
tool. This needs the `mcp` extra (`pip install "orchestrator[mcp]"`).

```yaml
mcp:
  calc:
    command: [python, calc_server.py]   # run in the pipeline's folder
    env: {API_TOKEN: $CALC_TOKEN}       # optional; $NAME comes from your environment
  search:
    url: http://127.0.0.1:8000/mcp
steps:
  - id: sum
    tool: calc.add
    args: {a: 2, b: 3}
  - id: explain
    instruction: Use the calculator to check the total in {{text}}.
    inputs: {text: $inputs.text}
    tools: [calc.add]
    output: {total: integer}
```

Server names are identifiers (letters, digits and `_`). A command server gets only `env:` plus a few
safe variables from your environment (such as `HOME` and `PATH`), and this Python's folder comes
first on its `PATH`, so `python` is the Python that runs orchestrator. Write `$$` for a literal `$` in
an `env:` value. The values are never logged.

`orchestrator validate` and every run start each server once and list its tools, so a misspelled tool
name, or missing or unknown `args` on a tool step, fails before the run. A server that does not start,
or does not list its tools within 20 seconds, is a validation problem, and the message ends with the
server's last lines of stderr. Two tools that models would see under the same name (two servers'
tools, or a server's tool and a built-in or custom tool, such as `calc.add` and a tool named
`calc__add`) are a validation problem too. Other checks start nothing: `validate.problems()`,
`validate(pipeline)` without `start_servers=True`, and the checks `orchestrator draft` runs on what it
writes only check that `<server>` is listed under `mcp:`. A run starts its servers before the first
step and stops them when it ends, whether it succeeds or fails. A sub-pipeline starts its own servers.

A tool returns the server's structured content (an object) when it sends some, and otherwise its text.
Servers built with the Python SDK wrap a plain return value as `{result: ...}`, so `calc.add` above
gives `{result: 5}`, and a later step reads `$sum.result`. An error from the server fails a tool step
with the server's message, and an agent sees the message as the tool's result. Agents call MCP tools
by names such as `calc__add`, because models accept only letters, digits, `_` and `-`, and the run
record shows that name for agent calls.

Every MCP server counts as code, as custom tools do: a command runs on your machine, and a URL server
is reached from it. So a pipeline written during a run may not list any server, and every MCP tool
counts as code.

## Models

Models are written `provider:model`, for example `anthropic:claude-sonnet-5-5` or
`lmstudio:qwen/qwen4-35b-a3b`. To override them on the command line, use `-m alias=provider:model`
for one alias, or `-m provider:model` for every step. [Models and providers](models.md) lists the
built-in providers and explains how to add your own servers.

## Runs, records and resuming

Each run writes `runs/<timestamp>-<name>-<id>/` containing:

| file | contents |
|-|-|
| `events.jsonl` | every step start and finish (with inputs and outputs), model call (tokens, timing), tool call, check result, review and full agent transcript |
| `outputs.json` | the pipeline's outputs |
| `report.md` | the inputs, the outputs in readable form and the files written (`report.pdf` too with `--pdf`) |
| `workspace/` | the files the steps worked on (unless you passed `--workspace`) |

`orchestrator run ... --resume runs/<id>` reruns a pipeline in the same run directory. A step whose
definition and resolved inputs match a step that already finished there is not run again: its
recorded value is reused. Everything else runs.

`events.jsonl` never holds the value of an environment variable whose name ends in `_KEY`, `_TOKEN` or
`_SECRET` (values of 8 or more characters), and of any variable whose value `http_request` put in a
header: wherever it appears, in tool calls, outputs or agent transcripts, it is written as `[redacted:NAME]`. A step whose record had to be redacted is not reused
when the run is resumed: it runs again, so later steps get the real value, not the placeholder.

## Python API

```python
from orchestrator import load_pipeline, run, validate

pipeline = load_pipeline("pipeline.yaml")
validate(pipeline)                      # raises PipelineError listing every problem
result = run(pipeline, {"topic": "bees"}, models={"default": "lmstudio:qwen/qwen4-35b-a3b"})
result.outputs, result.run_dir, result.usage, result.warnings
```

`arun(...)` is the async version.
