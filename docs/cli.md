# Command line

```text
orchestrator run PIPELINE [options]     run a pipeline and print its outputs as JSON
orchestrator validate PIPELINE...       check pipelines without running them
orchestrator show PIPELINE              print a pipeline's steps and their types
orchestrator plot PIPELINE [-o FILE]    draw a pipeline as a clickable HTML flow chart
orchestrator draft OUTLINE [options]    turn numbered steps or bullets into a pipeline
orchestrator tool new DESCRIPTION [options]  write a saved tool and its tests from a description
orchestrator tool list                  print the built-in tools and the saved tools
```

## run

| option | meaning |
|-|-|
| `-i name=value` | an input. The value is parsed as YAML, so `-i n=3` gives an integer and `-i 'xs=[1, 2]'` a list. `-i name=@file` reads the value from a file. Repeat for several inputs. |
| `--inputs-file FILE` | inputs from a YAML or JSON file |
| `-m alias=provider:model` | use this model for an alias, such as `-m fast=lmstudio:qwen/qwen4-35b-a3b` |
| `-m provider:model` | use this model for every step |
| `--runs-dir DIR` | where run folders go (default `runs/`) |
| `--workspace DIR` | the agents' working directory (default `<run folder>/workspace`) |
| `--resume RUN_DIR` | rerun in an earlier run's folder, reusing steps whose definition and inputs are unchanged |
| `--pdf` | also convert the run's `report.md` to `report.pdf` (needs [pandoc](https://pandoc.org/installing.html) and a LaTeX engine) |
| `--quiet` | no progress output |

Every run writes `report.md` in its run folder: the inputs, each output in readable form (markdown
text as written, lists of records as tables) and the files the run left in its workspace.

The exit status is 0 on success, 1 if the run failed (the failing step's path and the location of its
record are printed), 2 if the pipeline is invalid, and 130 if the run was interrupted with Ctrl-C
(`interrupted` is printed; a `--pdf` build that is under way is stopped, and an earlier `report.pdf`
is left as it was). A run interrupted before it finished ends its record with a `run_interrupted`
event, and its `report.md` says it was interrupted.

## validate

`orchestrator validate a.yaml b.yaml` prints `ok` or the list of problems for each file, and exits
with status 1 if any file has problems. Sub-pipeline files and Python helpers are checked too.

## show

`orchestrator show pipeline.yaml` prints the pipeline's inputs, its step tree (with each loop's
condition, each `when`, and each agent step's output type) and its outputs:

```text
headline-workshop: Draft headlines for several articles in parallel, refining each until an editor approves.
inputs:
  articles: list[string]
steps:
  headlines: for each article in $inputs.articles (max_parallel=4)
    refine: repeat until $edit.approved (max 3)
      draft: agent → string
      edit: agent → {approved: boolean, notes: string}
  extras: in parallel  [when len($inputs.articles) > 1]
    theme: agent → string
    best: agent → integer
```

## plot

`orchestrator plot pipeline.yaml` writes `pipeline.html`, a flow chart of the pipeline in one file
that works offline. Use `-o` to choose the file. Click any step for its instruction, inputs, output
type, checks, tools and model, and for the steps it reads from and the steps that use it. Sub-pipeline
files are drawn inside the step that runs them. See [tutorial 6](tutorials/06-flow-charts.md).

## draft

`orchestrator draft outline.md -o pipeline.yaml` turns an outline (numbered steps or bullet points)
into a pipeline. It runs a built-in pipeline:

1. Code splits the outline into numbered items (`2.1` for a sub-bullet of item 2).
2. An agent plans a step for every item. A code check rejects any plan that leaves an item uncovered.
   The plan gives a model only work that needs judgement or language (rating, summarizing, writing).
   Exact work (calling an API, parsing XML or CSV, counting, sorting, formatting) is planned as code:
   an expression, a tool step, or a Python function.
3. Another agent writes the YAML from the plan and the syntax reference, plus `helpers.py` with the
   Python functions the pipeline calls and `test_helpers.py` with tests for them. The validator, a
   check that every planned step, input and output is present, the helpers' tests and an independent
   reviewer must all accept it.

The helpers' tests make real calls (network requests, files) on your machine while drafting. They
run in a temporary folder, which is also their home folder, with your environment (API keys included) and are not sandboxed: they can
reach the network and your files. A test that must call a model finds its name in
`ORCHESTRATOR_TEST_MODEL`: the new pipeline's model (see `--model`).
Running them needs pytest, the `build` extra, which is installed on first use.
`--no-test` skips running them; they are still checked for syntax and for a test per function.
`helpers.py` and `test_helpers.py` are written beside the `-o` file (without `-o`, in the run folder),
and the pipeline needs `helpers.py` beside it to run. Read the helpers as you would read the YAML.

Anything the outline leaves open (sources, limits, formats) is decided by the planner and listed as
an assumption, both on stderr and as a comment block at the top of the file. Read them before running
the new pipeline.

```bash
orchestrator draft outline.md -o profiles.yaml --notes "use web_search; at most 10 companies"
orchestrator validate profiles.yaml && orchestrator run profiles.yaml -i 'companies=[Stripe, Patagonia]'
```

- `--name`: name for the new pipeline.
- `--model`: the default model for the new pipeline's agent steps. Without it, a model that a local
  [LM Studio](models.md) server is serving is used when there is one (a loaded model first), and
  otherwise `anthropic:claude-sonnet-5-5`.
- `--notes`: anything else the author should know, such as tools, constraints or pipeline files to reuse.
- `--no-test`: do not run the drafted helpers' tests.
- `-m`: the model used for drafting itself, as with `run`.

## tool new

`orchestrator tool new "count the words in a text file in the workspace" --name word_count` writes a
saved tool: `tools/word_count.py`, which defines the function `word_count`, and
`tools/test_word_count.py`, its tests. Pipelines beside the `tools/` folder can then use
`word_count` by name (see [Tools](pipelines.md#building-a-tool)). It runs a built-in pipeline:

1. An agent plans the function: its name, parameters, result fields, failure cases and tests.
   A code check refuses a name that is a built-in tool, a standard library module, or the name of a
   file that already exists in the folder.
2. Another agent writes the function and its tests. Three checks must accept them:
   - a code check of the function: it is the file's only public function and has typed
     parameters and a docstring. It returns a `TypedDict` class defined in the file, and it imports
     libraries outside the standard library only through `orchestrator._lazy.lazy_import`;
   - the tests, which run as `draft` runs a pipeline's helper tests: in a temporary folder that is
     also their home folder, with your environment, making real calls (pytest, the `build` extra, is
     installed on first use);
   - an independent reviewer, which compares the code and tests with the description and the plan.
3. Code saves both files.

- `--name`: the tool's name, a Python identifier. Without it, the planner chooses one. A name that
  cannot be used is refused before anything runs.
- `--to`: the folder to save the files in (default `tools/`).
- `--model`: the model that plans, writes and reviews the tool. Without it, a model that a local
  [LM Studio](models.md) server is serving is used when there is one (a loaded model first), and
  otherwise `anthropic:claude-sonnet-5-5`. A test that must call a model finds the same name in
  `ORCHESTRATOR_TEST_MODEL`.
- `--no-test`: do not run the tests. They are still checked for syntax and for a call to the tool.
- `--runs-dir`, `--quiet`: as with `run`.

Run the saved tests yourself with `pytest tools/test_word_count.py`.

## tool list

`orchestrator tool list` prints the built-in tools, then the saved tools in `./tools` and
`~/.config/orchestrator/tools`. Each saved tool is shown with the first line of its docstring, and
each built-in with the first sentence of its description, marked `[code]` when it counts as a code tool
(see the [tool reference](tools.md)). A saved tool is a
`<name>.py` file that defines a function `<name>`. The files are read, not run.
