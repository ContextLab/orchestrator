# Tool Library and Tool Builder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Grow orchestrator's 8 built-in tools into a library of about 80, add MCP servers, a scoped scratchpad and `orchestrator tool new`, so pipelines cover what general agent harnesses and research pipelines need.

**Architecture:** `src/orchestrator/tools.py` becomes a package `src/orchestrator/tools/`, with one module per category. A new library tool is a plain typed Python function. `tool_from_function` wraps it, and gains two hidden parameters (`workspace`, `context`) and a result type read from a `TypedDict` return annotation. Heavy libraries are imported through snoozy, so they install on first use. The tool builder is a built-in pipeline (`pipelines/tool.yaml`) that reuses the `draft` writer and checks.

**Tech Stack:** Python 3.11+, asyncio, snoozy, httpx, the `mcp` SDK, and per-category libraries (pypdf, python-docx, markdownify, openpyxl, pyarrow, duckdb, jmespath, sympy, matplotlib, scipy, statsmodels, nbclient, playwright, pillow, pytesseract, transformers, huggingface_hub, sentence-transformers, faster-whisper, bleak, pyserial, pylsl). System programs: pandoc, latexmk, ffmpeg, tesseract, gh, git.

**Spec:** `docs/superpowers/specs/2026-12-11-tool-library-design.md`

## Global Constraints

- Tests are real: no mocks, no stubbed services. Network tests are marked `@pytest.mark.network`; tests that cost money or post outside are marked `@pytest.mark.live`. A test with a missing target calls `pytest.skip("<what is missing>")` and never passes vacuously.
- Every tool returns JSON-like data. Every failure raises `ToolError("<what failed>: <how to fix>")`.
- An empty result is allowed only when it is the true answer.
- Paths go through `ToolContext.path()`, which confines them to the workspace. The exceptions are devices, URLs, Hugging Face repos, and pipeline or global scratchpads.
- A missing system program raises `ToolError` naming the install command for macOS (`brew install X`), Debian/Colab (`apt-get install -y X`) and conda.
- Text output is capped with `_truncate` (`MAX_OUTPUT_CHARS = 20_000`) unless a tool documents a larger cap.
- Secrets come only from environment variables. Tool-call logs redact the values of environment variables whose names end in `_KEY`, `_TOKEN` or `_SECRET`.
- Every tool that runs programs or code joins `CODE_TOOLS`, as do all saved custom tools.
- snoozy auto-install is on by default; `ORCHESTRATOR_AUTO_INSTALL=0` turns it off.
- `ruff check src tests` clean. `sphinx-build -W docs` clean. `pytest -m "not live"` green before every commit.
- Commit message trailer (every commit):
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01DcKtysvMEEPwHg6b8A3ufx
  ```

## Build routing (the user's experiment)

- Each tool task below is tagged E, C or O:
  - **E** is built by local `lmstudio:qwen/qwen4-35b-a3b`, through `orchestrator tool new` once Task 8 lands. Each E task is `orchestrator tool new "<the task's interface line>" --name <tool> --to build/E/ --model lmstudio:qwen/qwen4-35b-a3b`; its run record under `runs/` gives the seconds and tokens for the log. The lead moves the accepted function into its category module and registers it.
  - **C** is built by a Sonnet subagent.
  - **O** is built by the lead.
- Every E or C result is reviewed by an Opus subagent before acceptance. The reviewer runs the tests, reads the code against this plan and the spec, and replies `ACCEPT` or `REJECT: <fixes>`.
- After two rejections a task moves up a tier: E to C, then C to O.
- Each attempt is logged in `notes/build-experiment.md` as one line: `task | route | attempt | verdict | reason | tokens`.

## Review Focus

1. A path that escapes the workspace through a symlink or `..` in any new file tool (move, copy, delete, patch, find). Expect `ToolError`, not a write outside. Test owner: Task 10.
2. Binary or huge inputs: a 500-page PDF, a binary file passed to `search_files`, a 100 MB download. Expect page ranges, skipped binaries and size caps, never a hang or a memory blow-up. Test owners: Tasks 10, 11, 14.
3. A missing system program (pandoc, latexmk, ffmpeg, tesseract, gh). Expect `ToolError` with the three install commands. Test owner: Task 2, using `system_program("definitely-not-installed-xyz")`.
4. A stalled network call. Expect `ToolError` after the context's `fetch_timeout`, never a hang. Test owner: Task 14, against `https://10.255.255.1` (unroutable).
5. Concurrent scratchpad writers in separate processes. Expect every line intact and none lost. Test owner: Task 4.

---

## Phase A: engine (all O)

### Task 1: Split tools.py into a package

**Files:**
- Create: `src/orchestrator/tools/__init__.py`, `core.py` (ToolContext, ToolError, ToolSpec, `_schema`, `_truncate`, `tool_from_function`, `_annotation_schema`, `run_process`), `files.py`, `shell.py`, `web.py`
- Delete: `src/orchestrator/tools.py`
- Test: `tests/test_tools.py` (unchanged; it must pass as is)

**Interfaces:**
- Produces:
  - `orchestrator.tools.BUILTIN_TOOLS: dict[str, ToolSpec]`
  - `orchestrator.tools.CODE_TOOLS: frozenset[str]`
  - every name `runtime.py` and `validate.py` import today, re-exported from `orchestrator/tools/__init__.py`
  - each category module exposes `TOOLS: list[ToolSpec]` and `CODE: set[str]`, and `__init__` assembles them.

- [ ] Step 1: Move the code without changing behaviour. `__init__` imports the category modules in a fixed order and builds `BUILTIN_TOOLS` and `CODE_TOOLS`. It raises `RuntimeError` on a duplicate tool name.
- [ ] Step 2: Run `pytest -q -m "not live"` and `ruff check src tests`. Expect the same pass count as before (225 passed).
- [ ] Step 3: Commit "tools: split into a package by category".

### Task 2: snoozy, extras and system programs

**Files:**
- Create: `src/orchestrator/_lazy.py`
- Modify:
  - `pyproject.toml`: add `snoozy>=0.1` to dependencies; add extras `documents`, `data`, `stats`, `plot`, `notebooks`, `browser`, `images`, `audio`, `video`, `hf`, `embeddings`, `devices`, `mcp`, `research`, and `all` (the union)
  - `src/orchestrator/__init__.py`: export `set_autoinstall`
  - `tools/core.py`
- Test: `tests/test_lazy.py`

**Interfaces:**
- Produces:
  - `lazy_import(module: str, extra: str, purpose: str) -> ModuleType`, which raises `ToolError` instead of `ImportError`
  - `set_autoinstall(on: bool) -> None`
  - `system_program(name: str, *, brew: str, apt: str, conda: str) -> str` returns the absolute path or raises `ToolError`

- [ ] Step 1: Write the tests.
  - `test_lazy_import_returns_installed_module`: `lazy_import("yaml", "documents", "x")` is the `yaml` module.
  - `test_missing_extra_with_autoinstall_off_names_pip_command`: monkeypatch `ORCHESTRATOR_AUTO_INSTALL=0` and call `lazy_import("pylsl", "devices", "LSL")`. It raises `ToolError` and the message contains `pip install "orchestrator[devices]"`. Skip if pylsl is already installed.
  - `test_system_program_missing`: `system_program("definitely-not-installed-xyz", brew="b", apt="a", conda="c")` raises `ToolError` whose message contains `brew install b`, `apt-get install -y a` and `conda install c`.
  - `test_system_program_found`: `system_program("git", ...)` ends with `/git`.
- [ ] Step 2: Run the tests and see them fail.
- [ ] Step 3: Implement with `snoozy.LazyImporter("orchestrator", env_var="ORCHESTRATOR_AUTO_INSTALL", set_autoinstall_name="orchestrator.set_autoinstall")`, plus `shutil.which`.
- [ ] Step 4: Run the tests and see them pass. Run `pip install -e .` and confirm `pip show snoozy`.
- [ ] Step 5: Commit, and add `snoozy` to requirements wherever the project lists them.

### Task 3: ToolContext identity and typed library functions

**Files:**
- Modify:
  - `tools/core.py`: ToolContext gains `run_id: str = ""`, `step_path: str = ""`, `pipeline_name: str = ""`, and `data_dir: Path` (default `Path(os.environ.get("ORCHESTRATOR_DATA_DIR", "~/.local/share/orchestrator")).expanduser()`)
  - `runtime.py`: fill these in per step, giving each step call its own `dataclasses.replace(ctx, step_path=...)`
  - `tool_from_function`
- Test: `tests/test_tools.py`

**Interfaces:**
- Produces:
  - `tool_from_function(name, fn, *, result_type: Type | None = None, description: str | None = None) -> ToolSpec`
  - The parameters `workspace: str` (the workspace path) and `context: ToolContext` are hidden from the model.
  - Without `result_type`, the result type comes from a `TypedDict` return annotation through a new `types.from_annotation(ann) -> Type`, and is `ANY` otherwise.

- [ ] Step 1: Write the tests.
  - `test_context_param_hidden_and_passed`: a function `def f(x: int, context: ToolContext) -> dict` gives a schema with properties `["x"]`, and calling it sees `context.workspace`.
  - `test_typed_dict_return_becomes_result_type`: `class R(TypedDict): n: int; s: str`; then `tool_from_function("f", f).result_type == obj(n=INTEGER, s=STRING)`.
  - `test_run_records_step_path_in_context`: a real pipeline with a custom tool that returns `context.step_path`; its output equals the step id.
- [ ] Steps 2–4: fail, implement, pass.
- [ ] Step 5: Commit.

### Task 4: scratchpad, memory, task_list

**Files:**
- Create: `src/orchestrator/tools/memory.py`
- Test: `tests/tools/test_memory.py`

**Interfaces:**
- Consumes: Task 3 context fields.
- Produces:
  - `scratchpad(action: str, scope: str = "run", pad: str = "shared", path: str | None = None, text: str | None = None, context) -> dict`
    - `action` is one of `read | append | write | list | delete`.
    - `path=None` means `notes.md`.
    - Returns `{scope, pad, path, text?, files?}`.
  - `memory(action: str, key: str | None = None, value: Any = None, scope: str = "run", pad: str = "shared", context) -> dict`, with `action` one of `get | set | delete | list`. Values are stored in `memory.json` inside the pad.
  - `task_list(action: str, task: str | None = None, task_id: int | None = None, status: str | None = None, context) -> dict` is run-scoped, stored in `.scratch/run/tasks.json`, and returns `{tasks: [{id, task, status}]}`.
- Scope folders are exactly as in the spec table. Writes hold `fcntl.flock(LOCK_EX)` on `<pad>/.lock`. Waiting more than 30 s raises `ToolError("scratchpad '<pad>' is locked by another writer")`.

- [ ] Step 1: Write the tests (all with `ORCHESTRATOR_DATA_DIR=tmp_path/"data"`).
  - `test_run_scope_append_then_read`: two appends give a read with both lines in order.
  - `test_scopes_are_separate`: a `run` write is not visible in `pipeline` scope.
  - `test_global_pad_shared_across_contexts`: two ToolContexts with different workspaces see the same global pad text.
  - `test_concurrent_appends_from_processes`: two `multiprocessing` processes each append 200 lines to the same global pad; the result has 400 complete lines.
  - `test_path_escape_refused`: `path="../x"` raises `ToolError`.
  - `test_memory_set_get_list`
  - `test_task_list_add_update`
- [ ] Steps 2–4: fail, implement, pass.
- [ ] Step 5: Commit.

### Task 5: Saved tools lookup, refusal of shadowing, custom tools are code

**Files:**
- Modify: `runtime.py:100-106`, `validate.py:100-112` and `:392-400`, `spec.py` (no schema change)
- Test: `tests/test_runtime.py`, `tests/test_validate.py`

**Interfaces:**
- Produces: `resolve_tool(name: str, pipeline: Pipeline) -> ToolSpec`, in `tools/__init__.py`. The search order is:
  1. built-in
  2. `pipeline.tools` map
  3. `<base_dir>/tools/<name>.py:<name>`
  4. `~/.config/orchestrator/tools/<name>.py:<name>`
- A `tools:` map entry with a built-in's name raises a validation error, `"'<name>' is a built-in tool; choose another name"`.
- `validate.code_execution` treats every non-built-in tool as code.

- [ ] Step 1: Write the tests.
  - `test_bare_saved_tool_found_in_pipeline_tools_dir`
  - `test_user_tools_dir_found`, with `HOME=tmp_path`
  - `test_shadowing_builtin_refused`
  - `test_custom_tool_counts_as_code`
- [ ] Steps 2–4: fail, implement, pass.
- [ ] Step 5: Commit.

### Task 6: Images in agent context (view_image)

**Files:**
- Create: `tools/images.py` (the `view_image` part only)
- Modify:
  - `providers.py`: each provider's `add_tool_results` accepts `ToolResult.images: list[Path]`, and sends them as a following user message in the provider's image format (Anthropic `image` blocks with base64; OpenAI-compatible `image_url` data URLs)
  - `agent.py`
- Test: `tests/test_live.py` (vision, real models), `tests/tools/test_images.py`

**Interfaces:**
- Produces: `view_image(path: str, context) -> {path, width, height, attached: true}`. It registers the image on `context.attach_images` (a list on ToolContext, drained by the agent loop).
- A model without vision raises `ToolError("model <m> does not accept images; use a vision model such as ...")`.
- Vision is detected by an `images: bool` provider capability. It is set in models config; LM Studio's `/api/v0/models` type `vlm` means true.

- [ ] Step 1: Write the tests.
  - `test_view_image_returns_size` (a PNG drawn with Pillow).
  - Live, Anthropic: an agent step with `view_image` on a PNG of the text "orchestrator 42" answers with an output containing "42".
  - Live, LM Studio vlm, skipped if none is loaded: same assertion.
- [ ] Steps 2–4: fail, implement, pass.
- [ ] Step 5: Commit.

### Task 7: MCP servers

**Files:**
- Create: `src/orchestrator/mcp_client.py`
- Modify:
  - `spec.py`: top-level key `mcp: dict[str, McpServer]`, where `McpServer = {command: list[str]} | {url: str}`, plus optional `env: dict[str, str]`
  - `runtime.py`, `validate.py`
  - `TOP_LEVEL_KEYS`
- Test: `tests/test_mcp.py`

**Interfaces:**
- Produces: `async open_mcp_tools(servers: dict[str, McpServer]) -> AsyncContextManager[dict[str, ToolSpec]]`. Tools are named `<server>.<tool>`, and the schema is taken from the server's `inputSchema`.
- stdio servers count as code tools.
- Validation lists the server tools by starting each server once, behind a 20 s timeout.

- [ ] Step 1: Write a real test server, `tests/fixtures/mcp_echo_server.py`, using the `mcp` SDK's FastMCP, with one tool `add(a: int, b: int) -> int`.
  - `test_mcp_tool_step`: a pipeline with `mcp: {calc: {command: [python, tests/fixtures/mcp_echo_server.py]}}` and a tool step `calc.add` with `{a: 2, b: 3}` outputs 5.
  - `test_mcp_unknown_tool_is_validation_error`
- [ ] Steps 2–4: fail, implement, pass.
- [ ] Step 5: Commit.

### Task 8: `orchestrator tool new` (the tool builder)

**Files:**
- Create: `src/orchestrator/pipelines/tool.yaml`
- Modify:
  - `cli.py`: subcommand `tool new DESCRIPTION [--name] [--to DIR=./tools] [--model] [--runs-dir] [--no-test]`, plus `tool list`, which prints built-in and saved tools with their first docstring lines
  - `drafting.py`, to reuse `helpers_pass_tests` with a single-function file
- Test: `tests/test_toolbuilder.py`

**Interfaces:**
- Produces two files:
  - `<to>/<name>.py`, defining `def <name>(...) -> <TypedDict>`, with typed parameters and a docstring
  - `<to>/test_<name>.py`, containing real tests
- Pipeline steps:
  1. plan (instruction: name, parameters, result fields, failure cases, test plan)
  2. write (instruction → `{code, tests}`), with checks: `helpers_pass_tests`, an AST check that exactly one public function is named `<name>`, and a review against the plan
  3. save (function step)
- The default model is `local_model()`.

- [ ] Step 1: Write the tests.
  - `test_tool_new_live_local`: marked live, skipped without LM Studio. `orchestrator tool new "count the words in a text file in the workspace" --name word_count --to tmp` produces both files; the produced tests pass when run; and a pipeline using the bare name `word_count` runs and gives the right count on a real file.
  - `test_tool_list_shows_builtin_and_saved`
- [ ] Steps 2–4: fail, implement, pass, running live on qwen.
- [ ] Step 5: Commit. Then copy this flow into the build procedure: each E task is `orchestrator tool new "<the task's interface line>" --name <tool> --to build/E/`. The lead moves the accepted function into its category module and registers it.

---

## Phase B: library tools

Each task below is one category module plus its test file `tests/tools/test_<category>.py`. For every tool, the line gives the signature, the route, and the test that must pass. The hidden parameters `workspace` and `context` are omitted. Results are TypedDicts with the fields shown.

### Task 9: GitHub test repository (O, outward action approved by the user)

- [ ] Run `gh repo create <user>/orchestrator-tool-tests --private --add-readme`.
- [ ] Record the name in `notes/` and in the `ORCHESTRATOR_TEST_REPO` env var of the test runner. Never commit the name to public files.

### Task 10: Files (`tools/files.py`)

- `read_file(path, start_line: int | None, end_line: int | None) -> {path, content, total_lines}` (O, extends the existing tool). Test: lines 2–3 of a 5-line file.
- `edit_file(path, old, new, replace_all: bool = False)` (O). Test: `replace_all` changes 3 occurrences; without it, a doubled match raises an error.
- `find_files(pattern: str, path: str = ".") -> {files: list[str]}` (E). Test: `**/*.py` finds nested files in sorted order and excludes `.scratch`.
- `search_files(pattern, path=".", include: str | None, context_lines: int = 0, names_only: bool = False, max_matches: int = 200) -> {matches: [{file, line, text, before, after}], truncated}` (E). Tests: regex hit with context; a binary file is skipped; the cap sets `truncated`.
- `apply_patch(patch: str) -> {files: list[str]}` (C). This is a unified diff, applied all or nothing. Tests: a two-file patch; a hunk that fails to apply leaves both files unchanged; a `../` target is refused.
- `move_file(src, dst)`, `copy_file(src, dst)`, `delete_file(path)` (E). Tests: a round trip; a symlink pointing outside the workspace is refused; deleting a directory needs `recursive=True`.
- `file_info(path) -> {path, size, modified, is_dir, mime}` (E).

### Task 11: Documents (`tools/documents.py`, extra `documents`)

- `read_pdf(path, first_page: int = 1, last_page: int | None) -> {pages: [{page, text}], total_pages}` (E, pypdf). Test: a PDF made by `report_pdf` gives back its text; a 600-page PDF read with `last_page=2` returns 2 pages.
- `read_docx(path) -> {text, paragraphs}` (E, python-docx). The test builds the docx with python-docx.
- `html_to_markdown(html: str | None, path: str | None) -> {markdown}` (E, markdownify).
- `convert_document(path, to: str, output: str) -> {output}` (E, pandoc via `system_program`).
- `markdown_to_pdf(path, output) -> {output}` (C). Reuses `report.report_pdf`'s hardened pandoc.
- `read_table(path, sheet: str | None, limit: int = 1000) -> {columns, rows, total_rows}` and `write_table(path, columns, rows) -> {path, rows}` (E). They handle csv, tsv, xlsx and parquet. Tests: a round trip per format.
- `compile_latex(path, engine: str = "pdflatex", bibliography: str = "auto") -> {pdf, errors: [{file, line, message}], warnings: int}` (C). Uses latexmk if present, otherwise engine + bibtex/biber + engine ×2. Tests: a doc with `\cite` and a `.bib` compiles with resolved citations (pdftotext has no `[?]`); a deliberate `\badcommand` gives an error at the right line. Skipped with the install hint if TeX is absent.

### Task 12: Data and analysis (`tools/data.py`, extras `data`, `stats`, `plot`)

- `sql_query(sql: str, files: list[str] | None, database: str | None) -> {columns, rows, row_count}` (C, duckdb). CSV and parquet files are views named by file stem; `database` is a SQLite file. Test: a join of two CSVs with the expected sums.
- `describe_table(path) -> {rows, columns: [{name, kind, missing, distinct: [{value, count}] | null, min, max, median, lowest: list, highest: list}]}` (E). Test: the planted penguin file (`tests/fixtures/penguins_messy.csv`, copied from the scratchpad) shows `3.25` among `body_mass_g`'s lowest values, and both `adelie` and `Adelie` in `distinct`.
- `json_query(expression: str, data: Any | None, path: str | None) -> {result}` (E, jmespath).
- `calculate(expression: str) -> {result: str, numeric: float | None}` (E, sympy `sympify` with `evaluate=True`, `__` refused). Tests: `integrate(x**2, (x, 0, 3))` gives `9`; `__import__('os')` is refused.
- `plot(path | rows, kind: str, x, y: str | None, group: str | None, title: str, output: str) -> {output, points: int, dropped: int}` (C, matplotlib Agg). Kinds are scatter, line, bar, hist and box. Test: the PNG exists, `points + dropped == rows`, and the image is 1600×1000.
- `stats(test: str, path, columns: list[str], group: str | None, options: dict | None) -> {test, statistic, p_value, df, effect_size, n, details}` (C, scipy/statsmodels). Tests are describe, ttest, paired_ttest, correlation (pearson/spearman), regression (OLS formula), anova and chi_square, each checked against values computed by hand with scipy in the test.

### Task 13: Running code (`tools/process.py`, `tools/dev.py`)

- `start_process(command: str, name: str) -> {name, pid}`, `read_process(name, max_chars: int = 20000) -> {output, running, exit_code}`, `write_process(name, text)`, and `stop_process(name) -> {exit_code}` (C). Processes are kept per run in the ToolContext registry and killed when the run ends. Tests: start `python -u -c` reading stdin and echoing; read the echo back; stop it; and no orphan remains after the run (checked with `os.kill(pid, 0)`).
- `python_env(code: str, packages: list[str], timeout: float = 300) -> {exit_code, stdout, stderr, timed_out}` (C). Creates a venv under `.scratch/run/venv-<hash of packages>` with `uv` if present, else `python -m venv`, and reuses it per package set. Test: `packages=["tabulate"]` with code that imports it gives exit code 0.
- `run_notebook(path, timeout: float = 600) -> {cells: [{index, outputs, error}], ok}` (C, nbclient). Test: a notebook with a deliberate error in cell 2 gives `ok=false` and an error at index 2.
- `run_tests(path=".", args: list[str] = []) -> {passed, failed, errors, skipped, failures: [{test, message}]}` (E, pytest via JUnit XML).
- `lint(path=".") -> {issues: [{file, line, code, message}]}` (E, ruff `--output-format json`).

### Task 14: Web and APIs (`tools/web.py`)

- `web_fetch(url, format: str = "text")` (O, extends the existing tool with `markdown` and `html`).
- `download_file(url, path, max_mb: float = 200) -> {path, bytes, content_type}` (E). Streams the download and aborts past the cap. Tests: arXiv PDF 1706.03762; a 1 MB cap on a larger file raises an error.
- `http_request(method, url, headers: dict | None, json: Any | None, body: str | None) -> {status, headers, json | text}` (C). A `$NAME` header value is replaced from the environment and redacted in logs. Tests: POST to `https://httpbin.org/post` echoes the JSON; a missing env var raises `ToolError`; the run's `events.jsonl` never contains the secret's value; the timeout to `10.255.255.1` raises `ToolError` (Review Focus 4).
- `browser(action: str, url: str | None, selector: str | None, text: str | None, output: str | None) -> {url, title, text?, screenshot?}` (C, playwright). One browser per run. Actions are open, click, type, text and screenshot. Test: `https://www.meetboston.com/` text contains "Upcoming Events", the JavaScript-built content our curl missed.
- `weather(place: str, days: int = 3) -> {place, latitude, longitude, days: [{date, high_c, low_c, precip_probability, precip_mm, summary}]}` (E, Open-Meteo geocoding + forecast). Test: "Boston, MA" returns a latitude near 42.36.
- `stock_quote(symbol: str) -> {symbol, price, currency, time, source}` (E; source chosen at build time, keyless or env-key, documented). Test: AAPL price > 0.
- `news_headlines(feeds: list[str] | None, query: str | None, limit: int = 20) -> {items: [{title, link, published, source}]}` (E). The default feeds are a few public RSS feeds, fixed in the module. Test: at least one item; `query` filters by title.
- `wikipedia(title: str | None, search: str | None, language: str = "en") -> {title, url, extract | results}` (E, MediaWiki REST). Test: "Python (programming language)" extract contains "Guido".

### Task 15: Research (`tools/research.py`)

- `arxiv_search(query: str, max_results: int = 20, sort: str = "relevance") -> {papers: [{id, title, authors, published, summary, pdf_url}]}` (E). Reuses the arXiv lessons in `pipelines/draft.yaml`: phrases joined with OR. Test: `"attention is all you need"` finds 1706.03762.
- `semantic_scholar_search(query, limit=20) -> {papers: [{paper_id, title, year, authors, venue, citation_count, doi}]}` (E). Test: a known paper by title.
- `fetch_paper(id_or_doi: str) -> {title, source_url, pages: int, text}` (C). arXiv id → PDF → read_pdf; DOI → Unpaywall/Crossref link. Test: 1706.03762 text contains "Transformer".
- `check_citation(title: str, authors: list[str] | None, year: int | None) -> {found, match: {title, doi, year, authors} | null, score}` (C). Test: a real citation is found with score > 0.9; a made-up title is not found.
- `dataset_search(query, source="huggingface") -> {datasets: [...]}` and `download_dataset(id, source, split: str | None, path) -> {path, rows | files}` (C). Test: `scikit-learn/iris` downloads 150 rows.

### Task 16: Hugging Face and models (`tools/hf.py`, `tools/models.py`, extras `hf`, `embeddings`)

- `hf_download(repo_id, kind: str = "model", filename: str | None, path: str | None) -> {path, files}` (E). Test: `sshleifer/tiny-gpt2` `config.json`.
- `hf_run_model(task: str, model: str, inputs: Any, options: dict | None) -> {outputs}` (C, transformers pipeline on CPU or MPS). Test: `sentiment-analysis` with `distilbert-base-uncased-finetuned-sst-2-english` labels "I love this" POSITIVE.
- `hf_bucket(action: str, bucket: str, path: str = "", local: str | None, max_bytes: int = 1_000_000) -> {files | text | bytes_read | path}` (C, `HfFileSystem`, paths `hf://buckets/<bucket>/...`). Actions are list, read (streamed in chunks up to `max_bytes`), download and upload. Test, live: upload to, list and read a bucket named by `ORCHESTRATOR_TEST_BUCKET`; skip if unset.
- `ask_model(prompt: str, model: str | None, system: str | None) -> {text, model}` (C). Uses the pipeline's models config; the default is the step's own model. Test, live: Anthropic answers "2+2" with "4".
- `embed_index(paths: list[str], index: str = "default", model: str = "sentence-transformers/all-MiniLM-L6-v2") -> {chunks, index}` and `embed_search(query, index="default", k=5) -> {hits: [{path, chunk, score}]}` (C). Stored in `.scratch/run/embeddings/<index>`. Test: three small files; a query about cats ranks `cats.txt` first.

### Task 17: Code and version control (`tools/vcs.py`)

- `git(action: str, args: dict) -> {...}` (C). Actions are status, diff, log, add, commit, branch, checkout and push; each returns structured fields (for example status → `{branch, staged, unstaged, untracked}`). Tests use a real repository in `tmp_path`; push goes to the Task 9 repo, marked live.
- `github(action: str, repo: str, args: dict) -> {...}` (C, `gh`). Actions are issue_list, issue_create, issue_comment, pr_list, pr_create and pr_view. Test, live, on the Task 9 repo: create an issue, comment on it, list it, then close it.

### Task 18: Images, audio, video (`tools/images.py`, `tools/media.py`, extras `images`, `audio`, `video`)

- `image_edit(path, output, resize: list[int] | None, crop: list[int] | None, rotate: float | None, format: str | None) -> {output, width, height}` (E, Pillow).
- `ocr(path, language="eng") -> {text}` (E, pytesseract + `system_program("tesseract")`). Test: the PNG of "orchestrator 42" gives text containing "42".
- `generate_image(prompt, output, model: str | None, size: str = "1024x1024") -> {output, model}` (C). Uses HF Inference (HF_TOKEN) or OpenAI (OPENAI_API_KEY). Test, live: the file exists and is a valid image.
- `transcribe(path, model: str = "base", language: str | None) -> {text, segments: [{start, end, text}]}` (C, faster-whisper locally). Test: a WAV made with macOS `say` (skipped elsewhere) of "the quick brown fox" contains "quick brown fox".
- `video_frames(path, output_dir, every_seconds: float | None, times: list[float] | None, max_frames: int = 32) -> {frames: list[str]}` (E, ffmpeg). The test video is made with ffmpeg `testsrc`.
- `video_edit(action, path, output, start: float | None, end: float | None, paths: list[str] | None) -> {output, duration}` (E). Actions are trim, extract_audio and concat.
- `describe_video(path, question: str, frames: int = 8) -> {answer}` (C). Uses video_frames, then attaches the frames through Task 6 to the step's vision model. Test, live: a testsrc video with the text "42" drawn on it is described as containing 42.
- `generate_video(prompt, output, model: str | None, seconds: float = 4) -> {output, model}` (C). Hosted HF endpoint. Test, live, behind `ORCHESTRATOR_TEST_VIDEO=1`. Try local Wan 2.2 5B or LTX on the user's Mac and report the result; add a local path only if it works.

### Task 19: Devices (`tools/devices.py`, extra `devices`; local only)

- `serial_port(action, port: str | None, baudrate: int = 9600, data: str | None, timeout: float = 2) -> {ports | written | data}` (C, pyserial). Actions are list, write and read. Test: an `os.openpty()` pair; write on one end and read on the other through the tool.
- `bluetooth(action, address: str | None, characteristic: str | None, data: str | None, seconds: float = 5) -> {devices | value | notifications}` (C, bleak). Actions are scan, read, write and subscribe. Test: scan returns a list. If the OS reports no adapter or no permission, the test is skipped with that message.
- `lsl(action, stream: str | None, type: str | None, samples: list[list[float]] | None, seconds: float = 2) -> {streams | samples | pushed}` (C, pylsl). Actions are find, pull and push. Test: a real local outlet named "orc-test" (in a thread) is found and its 10 pushed samples are pulled in order.

### Task 20: People and utilities (`tools/people.py`, `tools/util.py`)

- `ask_human(question: str, choices: list[str] | None) -> {answer}` (C). Reads from the controlling terminal; non-interactive runs raise `ToolError`. Tests: piping "yes" through a pty gives "yes"; with stdin not a tty, a `ToolError` is raised.
- `notify(channel: str, message: str, subject: str | None) -> {sent: true, channel}` (C). Channels are defined in `~/.config/orchestrator/notify.yaml` (smtp settings or a webhook URL, with secrets from env). Test, live, behind `ORCHESTRATOR_TEST_WEBHOOK`.
- `current_time(timezone: str = "UTC") -> {iso, timezone, unix}` and `wait(seconds: float) -> {waited}` (E, `wait` capped at 3600).

### Task 21: Tool reference page and CLI listing (O)

**Files:**
- Create: `docs/tools.md`, generated by `scripts/gen_tool_docs.py` from `BUILTIN_TOOLS`: name, description, parameters table, result fields, extra, system programs, and a minimal YAML example per tool.
- Modify: `docs/index.md` toctree, `docs/pipelines.md` Tools section (link to the new page), and `tests/test_docs.py` (the page is current: regenerating it gives an identical file).

- [ ] The test fails, then generate the page, then the test passes. Run `sphinx-build -W`, then commit.

### Task 22: Final checks and experiment report (O)

- [ ] `pytest -q -m "not live"` all green; then live tests on LM Studio and Anthropic; `ruff check src tests`; `sphinx-build -W`. Repeat all of them after any fix.
- [ ] Summarize `notes/build-experiment.md` for the user: tasks per route, acceptance on the first try, rejections by cause, and the estimated tokens moved off Opus.
- [ ] Commit and push.
