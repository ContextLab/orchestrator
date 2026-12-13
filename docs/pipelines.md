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
with problems fails the step. It may not run code on your machine: custom tools, MCP servers (a
command server runs on your machine; a URL server is reached from it), function steps, function
checks, every tool that counts as a code tool (`compile_latex`, `convert_document`, `git`, `github`,
`hf_bucket`, `hf_run_model`, `http_request`, `lint`, `markdown_to_pdf`, `python_env`,
`run_notebook`, `run_python`, `run_tests`, `shell`, `start_process` and `write_process`; each is
marked in the [tool reference](tools.md)) or is not built in (saved and MCP tools), whether a tool
step, an agent or a reviewer uses it, and sub-pipeline files that do any of these or cannot be read
are all refused. The same holds for every pipeline it starts in turn, and each step is checked again
as it runs. A generated pipeline may use only built-in tools that are not code tools. That
guarantees it cannot run code it wrote or chose; it does not make it harmless, since the other
tools read and write the workspace, reach the network and devices, and run fixed programs and models
on inputs it picks.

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

A step gives an agent tools with `tools: [name, ...]` (only the tools it lists), or calls one itself
with `tool: name` and `args:`. The built-in tools, by kind (the [tool reference](tools.md) has every
tool's description, parameters, result, extra, programs and an example step, and is generated from the
tools themselves):

| kind | tools |
|-|-|
| files in the run's workspace (paths cannot leave it) | `read_file`, `write_file`, `edit_file`, `apply_patch`, `list_files`, `find_files`, `search_files`, `move_file`, `copy_file`, `delete_file`, `file_info` |
| shell and Python | `shell`, `run_python`, `python_env`, `run_notebook`, `run_tests`, `lint` |
| background processes | `start_process`, `read_process`, `write_process`, `stop_process` |
| version control | `git`, `github` |
| the web | `web_search`, `web_fetch`, `download_file`, `http_request`, `browser`, `weather`, `stock_quote`, `news_headlines`, `wikipedia` |
| research | `arxiv_search`, `semantic_scholar_search`, `fetch_paper`, `check_citation`, `dataset_search`, `download_dataset` |
| Hugging Face and models | `hf_download`, `hf_run_model`, `hf_bucket`, `ask_model`, `embed_index`, `embed_search` |
| images | `view_image`, `image_edit`, `ocr`, `generate_image` |
| audio and video | `transcribe`, `video_frames`, `video_edit`, `describe_video`, `generate_video` |
| devices | `serial_port`, `bluetooth`, `lsl` |
| people and time | `ask_human`, `notify`, `current_time`, `wait` |
| documents and tables | `read_pdf`, `read_docx`, `html_to_markdown`, `convert_document`, `markdown_to_pdf`, `compile_latex`, `read_table`, `write_table` |
| data and analysis | `sql_query`, `describe_table`, `json_query`, `calculate`, `plot`, `stats` |
| memory | `scratchpad`, `memory`, `task_list` (see below) |

A tool's result is a typed object, so steps can use its fields (`$read.content`). Some tools need an
optional library (an *extra*, installed on demand) or a program such as `ffmpeg` or `pandoc`; the
reference says which. Tools that count as code tools are marked **Runs code as you** there: they
run code or commands that the step supplies (`shell`, `run_python`, `git` and others), or can send
any environment variable anywhere (`http_request`). The other tools still act on your machine: they
read and write the workspace, reach the network and devices, and run fixed programs (`ffmpeg`,
`tesseract`) and models on the inputs a step gives them; what they never do is run code a step wrote.

Tools have fixed time limits, which no pipeline setting changes. A tool that runs a program (`shell`,
`run_python`, `git`, `compile_latex`, `ffmpeg` for the media tools ...) or asks a model (`ask_model`,
`describe_video`) gives it 300 seconds, except `python_env` and `run_notebook`, which take a
`timeout` argument, and `start_process`, whose program has no time limit: it runs until it is
stopped (`stop_process`) or the run ends. One network request may take 30 seconds (`github` 60 seconds,
`generate_image` 2 minutes). `ask_human` waits up to 1 hour for an answer; `generate_video` up to 10
minutes on a provider and 30 minutes with `model="local"`; the Hugging Face tools that download or
load a model or dataset (`hf_download`, `hf_run_model`, `hf_bucket`, `download_dataset`,
`embed_index`, `embed_search`) up to 10 minutes. When `shell` or `run_python`
reaches its limit, the command and its child processes are stopped and the tool returns a result
with `timed_out: true` and `exit_code: -1`, not an error; the other tools fail with an error that
says the call timed out.

The web tools other than `http_request` refuse link-local and cloud-metadata addresses
(169.254.0.0/16, fe80::/10, the AWS, GCP, Alibaba and Oracle metadata addresses, and IPv6 forms that
embed them). The host name is checked after it is resolved, on every redirect, and a host that does
not resolve is refused; the tools that fetch with httpx also check the address they actually
connected to before reading the answer. localhost and private network addresses (10.x, 192.168.x,
...) stay reachable. The `browser` tool checks every request it can intercept, blocks service
workers, and checks the page's and its frames' final addresses before returning anything, but it has
known gaps: Chromium resolves names itself, so a DNS server that answers differently after the check
(DNS rebinding) can point a page or sub-request at a refused address, and a sub-request's redirect is
not intercepted again. Closing those needs a filtering proxy in front of the browser, which the tools
do not have.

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
an `env:` value. The values are never logged, and the parts taken from your environment (`$NAME`)
are hidden as `[redacted:NAME]` wherever the console, a server's error output, a tool error or the
run's files would show them, except ordinary variables such as `$HOME`, `$PATH`, `$USER`, `$TMPDIR`
and the `$LC_*` locale variables, and values shorter than 8 characters, which are never hidden. A
value written into the YAML itself is not hidden. A tool call that gets no answer within 5
minutes fails.

`orchestrator validate` and every run start each server and list its tools, so a misspelled tool
name, or missing or unknown `args` on a tool step, fails before the run. A server that does not start,
or does not list its tools within 20 seconds, is a validation problem, and the message ends with the
server's last lines of stderr. Two tools that models would see under the same name (two servers'
tools, or a server's tool and a built-in or custom tool, such as `calc.add` and a tool named
`calc__add`) are a validation problem too. Other checks start nothing: `validate.problems()`,
`validate(pipeline)` without `start_servers=True`, and the checks `orchestrator draft` runs on what it
writes only check that `<server>` is listed under `mcp:`. A run therefore starts each server twice:
once to validate (stopped again straight away) and once for the steps, before the first step,
stopped when the run ends, whether it succeeds or fails. A sub-pipeline starts its own servers the
same way, twice each time its step runs.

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

The last event of `events.jsonl` says how the run ended: `run_done` (with the outputs, the token
totals per model in `usage` and the `seconds`), `run_failed` (with the `error` and `usage`) or
`run_interrupted` (Ctrl-C, or a caller cancelling `arun`; with the `usage` and `seconds` so far). A
record with none of them belongs to a run that was killed or is still running. An interrupted run's
`report.md` says it was interrupted and lists no outputs.

`orchestrator run ... --resume runs/<id>` reruns a pipeline in the same run directory, and its first
line of progress says how the run it resumes ended. A step whose
definition and resolved inputs match a step that already finished there is not run again: its
recorded value is reused. Everything else runs.

The run's files (`events.jsonl`, `outputs.json`, `report.md`), the console and the tool errors an
agent sees never hold the value of an environment variable whose name ends in `_KEY`, `_TOKEN` or
`_SECRET` (values of 8 or more characters), nor of a variable whose value `http_request` put in a
header or an MCP server's `env:` took as `$NAME` (other than ordinary variables such as `HOME` and
the `LC_*` ones): wherever it appears, in tool calls, outputs or agent transcripts, it is written as
`[redacted:NAME]`. A value written into the pipeline's YAML itself is not hidden, and
`result.outputs` in Python keeps the real values. A step whose record had to be redacted is not
reused when the run is resumed: it runs again, so later steps get the real value, not the
placeholder.

The token counts of a run (per model in `result.usage` and the `run_done` event, and in total on the
console's last line and in `report.md`) include the model calls that the `ask_model` and
`describe_video` tools make, as well as the agent steps'.

## Python API

```python
from orchestrator import load_pipeline, run, validate

pipeline = load_pipeline("pipeline.yaml")
validate(pipeline)                      # raises PipelineError listing every problem
result = run(pipeline, {"topic": "bees"}, models={"default": "lmstudio:qwen/qwen4-35b-a3b"})
result.outputs, result.run_dir, result.usage, result.warnings
```

`arun(...)` is the async version.
