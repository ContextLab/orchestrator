# Tool library and tool builder: design

Date: 2026-12-11. Status: approved by the user 2026-12-11.

## Intent

orchestrator pipelines should be able to do, out of the box, roughly everything a general-purpose
agent harness (Claude Code, Codex CLI, Gemini CLI, opencode, Antigravity) lets its models do, plus
what research and data pipelines need (the llmXive research pipeline is the depth benchmark:
paper search, PDF text, citation checks, LaTeX, sandboxed Python, datasets, git). Where a job is
not covered, users should be able to describe a tool in words and get a tested one.

The audience is broad: researchers, other scientists, and developers building products in many
domains (image and video processing, autograders, content systems, search, device and robot
control, chatbots, tutors, batch-processing toolkits, guarded agent harnesses). Single-domain tools
(a robot arm, a vehicle bus) are not shared: they are what the tool builder and the
intermediate/advanced tutorials are for. A tool goes into the shared library when it is likely
to be of general use; every tool a beginner tutorial uses must be in the shared library.

This is part 1 of 2. Part 2, the documentation and tutorial overhaul, comes after this and
documents the finished library.

## Goals

- A built-in library of about 90 tools in the categories below. Each tool can be called by an
  agent (the model sees its name, description and parameter schema) and also used deterministically
  as a `tool:` step.
- MCP: a pipeline can list MCP servers, and their tools become usable like built-in ones.
- A shared scratchpad with a chosen scope (step, run, pipeline, global).
- `orchestrator tool new "<description>"`: drafts a tool (function + real tests), runs the tests,
  and saves it to a tools folder so pipelines can use it by name.
- Heavy dependencies are installed on demand with snoozy (user decision).
- Every tool has real tests (no mocks), a reference entry and an example.

## Non-goals

- Domain-specific tools (robotics, vehicles, lab instruments other than generic serial/BLE/LSL).
- A permission system beyond today's rule (user decision: a step can use exactly the tools it lists;
  every call is recorded in the run log). No extra gate for tools with outside effects.
- Rewriting the engine's step model.

## Anti-goals (would make this a failure even if it works)

- Tools that "succeed" with empty or placeholder results: a tool either returns real data or raises
  `ToolError` with a message that says what went wrong and how to fix it. (An empty result is fine
  only when it is the true answer, as with `web_search` finding nothing.)
- A heavy default install: `pip install orchestrator` must stay light; Colab notebooks must start fast.
- Mocked tests, or tests that skip their real assertion.
- Tool names or result shapes that are inconsistent with the existing eight tools.

## Constraints

- Python 3.11+ (current project floor), async tools `fn(ctx, **args)`, results are JSON-like and
  described by a `Type` (as today: `ToolSpec(name, description, parameters, result_type, fn)`).
- File paths are confined to the run's workspace (existing `ToolContext` rule), except where a tool
  is about something outside it by nature (device, URL, Hugging Face repo, global scratchpad).
- Secrets come only from environment variables (or the existing providers config); never from tool
  arguments written into logs. Tool logs redact known key variables.
- Tests: CLAUDE.md rules. Real calls. Network tests marked `network`; tests that need hardware use
  real software stand-ins the OS provides (a pseudo-terminal pair for serial, a local LSL outlet
  for LSL) and are skipped only for the part that needs a physical radio (BLE scanning reports
  "no adapter" as a skip, never a pass).
- Colab cannot reach LM Studio or local devices; local runs use LM Studio models (user decision).

## Approaches considered

1. **One big `tools.py`** (status quo, extended). Simple, but would grow to several thousand lines
   and mix unrelated concerns. Rejected.
2. **A `orchestrator.tools` package split by category, one registry** (chosen). Each category module
   defines its `ToolSpec`s; `orchestrator/tools/__init__.py` assembles `BUILTIN_TOOLS`. Heavy imports
   happen inside tool functions through snoozy, so importing the package stays cheap.
3. **A separate `orchestrator-tools` distribution.** Cleaner release split, but two things to
   version and document, and the user chose snoozy extras instead. Rejected.

Dependencies: the user chose on-demand install with ContextLab's `snoozy` (lazy importer that reads
the host's extras from installed metadata and installs them when first needed; env var
`ORCHESTRATOR_AUTO_INSTALL`, `orchestrator.set_autoinstall`). Extras in `pyproject.toml`, one per
heavy family (`documents`, `data`, `stats`, `browser`, `images`, `audio`, `video`, `hf`,
`devices`, `mcp`, `embeddings`). System programs that pip cannot install (TeX, pandoc,
ffmpeg, Tesseract) are found on PATH; when missing, the tool fails with the install command for
macOS, Debian/Colab (`apt-get`) and conda.

## Decided by the user

- On-demand install via snoozy.
- MCP included.
- Tools with outside effects are controlled like any other tool.
- Additions: LaTeX (compile, BibTeX/biber), Hugging Face (download/run models and datasets, stream
  from Storage Buckets), weather, stock quotes, news, Wikipedia, video, a scoped shared scratchpad
  with a write lock, Bluetooth, serial devices, Lab Streaming Layer, plots, statistics.
- Build experiment: easy, well-scoped tasks go to the local `qwen/qwen4-35b-a3b` (LM Studio);
  more complex but well-scoped tasks go to Sonnet subagents; an Opus subagent reviews and tests
  every result before it is accepted. This applies to tasks generally, not only tools.

## The catalogue

Names are snake_case verbs or nouns matching today's style. "(E)" marks an easy task, "(C)" a
complex one, "(O)" engine work done by the lead (Opus) — this is the routing for the build
experiment below.

**Files** — `read_file` (add optional `start_line`/`end_line`), `write_file`, `edit_file` (add
`replace_all`), `list_files`, `find_files` (glob) (E), `search_files` (regex, include glob,
context lines, names-only) (E), `apply_patch` (unified diff) (C), `move_file`, `copy_file`,
`delete_file` (E), `file_info` (size, modified, type) (E).

**Documents** — `read_pdf` (text by page range) (E), `read_docx` (E), `html_to_markdown` (E),
`convert_document` (pandoc) (E), `markdown_to_pdf` (reuses report.py's hardened pandoc) (C),
`read_table` / `write_table` (CSV, TSV, Excel, Parquet) (E), `compile_latex` (latexmk or
pdflatex + bibtex/biber, returns log errors with line numbers) (C).

**Data and analysis** — `sql_query` (SQLite or DuckDB over workspace files) (C), `describe_table`
(per-column counts, distinct values with counts, ranges, lowest/highest values) (E), `json_query`
(JMESPath) (E), `plot` (table + spec → PNG; returns the data actually plotted) (C), `stats`
(describe, t-test, correlation, regression, ANOVA, chi-square; returns statistics as numbers) (C),
`calculate` (safe arithmetic and SymPy) (E).

**Running code** — `shell`, `run_python` (existing), `start_process` / `read_process` /
`write_process` / `stop_process` (background jobs) (C), `python_env` (a per-run virtualenv with
listed packages and a time limit) (C), `run_notebook` (nbclient; returns cell outputs and errors)
(C), `run_tests` (pytest summary as data) (E), `lint` (ruff) (E).

**Web and APIs** — `web_search`, `web_fetch` (existing; add `format: text|markdown|html`),
`download_file` (E), `http_request` (method, headers, JSON body; header values may reference env
vars as `$NAME`) (C), `browser` (Playwright: open, click, type, screenshot, page text) (C),
`weather` (Open-Meteo forecast and geocoding) (E), `stock_quote` (source chosen during build;
needs a free, keyless or env-key source) (E), `news_headlines` (RSS/Atom feeds, defaults to a
few public feeds) (E), `wikipedia` (search and article fetch) (E).

**Research** — `arxiv_search` (E), `semantic_scholar_search` (E), `fetch_paper` (arXiv/DOI →
PDF → text) (C), `check_citation` (Crossref/arXiv lookup; returns match with confidence) (C),
`dataset_search` / `download_dataset` (Hugging Face, Zenodo) (C).

**Hugging Face and models** — `hf_download` (model, dataset or file) (E), `hf_run_model`
(transformers `pipeline` task, local) (C), `hf_bucket` (list, read, stream, write files in
`hf://buckets/...`) (C), `ask_model` (call another configured model; second opinion/advisor) (C),
`embed_index` / `embed_search` (local embeddings index over workspace files) (C).

**Code and version control** — `git` (status, diff, log, add, commit, branch, checkout, push) (C),
`github` (issues, pull requests, comments via `gh`) (C).

**Images, audio, video** — `view_image` (pass an image to a vision model as part of the agent's
context) (O), `image_edit` (resize, crop, convert, rotate) (E), `ocr` (Tesseract) (E),
`generate_image` (Hugging Face inference or OpenAI) (C), `transcribe` (Whisper; local or HF) (C),
`video_frames` (ffmpeg: extract frames at a rate or times) (E), `video_edit` (trim, extract audio,
concatenate) (E), `describe_video` (frames → vision model) (C), `generate_video` (hosted HF
endpoint first; local Wan/LTX only if a test on the user's Mac works) (C).

**Devices** — `serial_port` (list, open, read, write via pyserial) (C), `bluetooth` (BLE scan,
read, write, subscribe via bleak) (C), `lsl` (find streams, pull samples, push samples via pylsl)
(C). Local only; documented as such.

**Memory and coordination** — `scratchpad` (O): scopes `step`, `run`, `pipeline`, `global`; a
folder containing `notes.md` plus files; operations read, append, write, list, get_file, put_file;
writes hold an exclusive file lock (`fcntl.flock`, with a timeout error). Run-scoped pads live in
the run's workspace; pipeline and global pads live in the user data folder
(`~/.local/share/orchestrator/scratch/<name>`). `memory` (key–value remember/recall with the same
scopes, stored in the scratchpad folder as JSON) (E, after scratchpad), `task_list` (a to-do list
inside a run) (E).

**People** — `ask_human` (pauses a CLI run for typed input; in non-interactive runs it fails with
a clear error) (C), `notify` (email via SMTP settings or a Slack/generic webhook URL from config)
(C).

**Utilities** — `current_time` (timezone aware) (E), `wait` (E).

**Connectors** — MCP client (O): top-level `mcp:` key lists servers (stdio command or HTTP URL);
their tools are named `<server>.<tool>` and listed on steps like other tools. Uses the official
`mcp` Python SDK (extra `mcp`).

## Tool builder (O)

`orchestrator tool new "<description>" [--name NAME] [--to tools/] [--model M]`: a built-in
pipeline (`pipelines/tool.yaml`) reusing `draft.yaml`'s writer machinery and checks
(`helpers_pass_tests`, stub validation): plan the interface → write function + tests → run tests in
the throwaway home → independent review → save `tools/<name>.py` and `tools/test_<name>.py`.
Pipelines reference saved tools in their `tools:` map exactly as today (`name: tools/x.py:fn`);
a project-level `tools/` folder and a user-level folder are searched for bare names. Default model:
`local_model()` (as `draft`), so it runs on LM Studio by default.

## How the work gets done (the build experiment)

The routing marks above assign each task:
- (E) easy, well-scoped: sent to the local `qwen/qwen4-35b-a3b` through orchestrator itself — once
  the tool builder exists, by running it; before that, with a small build pipeline. This doubles
  as a real test of the tool builder on a local model.
- (C) complex but well-scoped: Sonnet subagents, each given the conventions in this document, the
  file to write, and the test rules.
- (O) engine work: the lead (Opus).
- Every (E) and (C) result is reviewed and tested by an Opus subagent before acceptance: it runs
  the tests, reads the code against this document, and either accepts or returns concrete fixes.
  Rejections and their causes are logged so the experiment's outcome (cost saved, rework rate) can
  be reported.
The same routing is used for documentation tasks in part 2.

## Order

1. Engine (O): package split, registry, snoozy, extras, `ToolContext` additions, scratchpad,
   `view_image`, MCP, tool builder.
2. (E) tools through the tool builder on qwen; (C) tools through Sonnet; Opus review of each.
3. Full checks (tests, ruff, docs build), commit per category.

## Left to the builder

- Exact parameter names within each tool, following existing style.
- Choice of stock-quote source (keyless or env-key, documented).
- Which RSS feeds `news_headlines` defaults to.
- Splitting a large tool (e.g. `git`) into several smaller tools if the schema gets unwieldy.

## Settled after the builder check

Marked **(my call)** where the lead decided; the user can overrule any of them.

- **Code-running tools (my call).** Every tool that runs programs or code joins `CODE_TOOLS`:
  `start_process`, `python_env`, `run_notebook`, `run_tests`, `lint`, `git`, `compile_latex`,
  `hf_run_model`, stdio MCP servers, and every saved custom tool. Today's rule therefore still
  covers them: a pipeline the model drafts may not use them unless the outline asks for code. The
  built-in `tool.yaml` is shipped code and not model-drafted, so the rule doesn't apply to it.
- **Saved tools (my call).** A saved tool is a plain typed function, sync or async, wrapped by
  `tool_from_function`, the same form as today's custom tools. Its result type is declared by the
  return annotation when it maps to a `Type`, and ANY otherwise. A file `tools/<name>.py` defines a
  function called `<name>`. A bare name on a step is looked up in this order:
  1. the pipeline's `tools:` map;
  2. `<pipeline dir>/tools/<name>.py`;
  3. `~/.config/orchestrator/tools/<name>.py`.

  A saved tool with the same name as a built-in one is refused with an error, never used in its
  place.
- **Tests with outside effects or costs (user decision).** A private throwaway GitHub repository
  under the user's account is created for the `github` and `git push` tests; its name is given
  to the tests in `ORCHESTRATOR_TEST_REPO`. Notification and paid-generation tests run when their
  targets are set in the environment, and are reported as skipped (not passed) when they are not.
- **`view_image` (my call).** The tool's text result says an image is attached, and the engine
  sends the image in a user message right after the tool result, through each provider's image
  format. On a model without image input, the step fails with an error that names the model and
  suggests a vision model. `describe_video` works the same way.
- **Scratchpad identity (my call).** Identities by scope:

  | scope | location | removed after |
  |-|-|-|
  | step | `<workspace>/.scratch/step/<step path>/` | never (kept for the record) |
  | run | `<workspace>/.scratch/run/` | never |
  | pipeline | `~/.local/share/orchestrator/scratch/pipeline/<pipeline name>/` | never |
  | global | `~/.local/share/orchestrator/scratch/global/<pad name>/` | never |

  A global pad's name is a tool argument (default `shared`). `ToolContext` gains `run_id`,
  `step_path`, `pipeline_name` and `data_dir`.
- **Experiment mechanics (my call).** A qwen task the Opus reviewer rejects twice goes to Sonnet. A
  Sonnet task rejected twice comes to the lead. Each task's route, tries, reviewer verdicts and
  reasons, and token counts go in `notes/build-experiment.md`. That file is gitignored with the
  other notes, and a summary of it is a deliverable of part 1, given to the user.
- **snoozy default.** On (the user chose on-demand install). `ORCHESTRATOR_AUTO_INSTALL=0` turns it
  off; a missing extra then fails with the `pip install "orchestrator[<extra>]"` command.
- **Tool count (my call).** "About 90" was an estimate. The catalogue above is the scope.
