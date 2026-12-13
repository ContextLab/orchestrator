# 4. Tools, workspaces and code

In this tutorial an agent writes a function and its tests. The tests are then run by a tool step, so
code reports whether they pass and the model never claims it. If they fail, another agent repairs
the code until they pass. You also write a custom tool and a function step.

## The pipeline

```{literalinclude} 04-tools-and-code/pipeline.yaml
:language: yaml
```

```{literalinclude} 04-tools-and-code/helpers.py
:language: python
```

## The workspace

Every run has a workspace directory, by default `runs/<run>/workspace/`, or the folder you pass with
`--workspace`. File tools read and write only inside it, and paths that leave it are refused. The
workspace's path is `$workspace` in expressions.

## Giving agents tools

`tools: [write_file, read_file]` lets the `write` step's agent create files. Agents get only the
tools their step lists. These are the built-in tools this tutorial uses; the
[tool reference](../tools.md) lists them all:

- `read_file`, `write_file`, `edit_file` and `list_files`, which work on the workspace
- `shell` and `run_python`, which run commands in the workspace and return
  `{exit_code, stdout, stderr, timed_out}`
- `web_search` and `web_fetch`

`shell` and `run_python` use the same Python environment as orchestrator itself, so `python -m
pytest` works if pytest is installed there. They are not a security sandbox: they run as you, so give
them only to steps that need them.

## Tool steps: code, not claims

The `tests` step is a **tool step**. It calls `shell` directly, with no model involved:

```yaml
- id: tests
  tool: shell
  args: {command: python -m pytest -q test_solution.py}
```

So `$tests.exit_code == 0` is a fact about the code. The `until` loop stops on it. The `repair` step
runs only `when:` the tests failed, and receives pytest's actual output.

## Function steps and custom tools

`summarize` is a **function step**: an ordinary Python function, called with the step's inputs.
Here it takes the last line of pytest's output.

`count_lines` is a **custom tool**, declared under `tools:` at the top of the pipeline. Here the
`lines` step calls it directly, like a built-in tool step. It could also be offered to an agent
(`tools: [count_lines]`); the function's type hints and docstring would then tell the model how to
call it. A parameter named `workspace` receives the workspace path in either case and is not shown to
a model.

Counting lines is exact work, so code does it and the `describe` agent only writes the description.
An earlier version asked the agent to count, and nothing checked the number it reported. Give a
model only the parts that need judgement or language.

## Run it

```bash
orchestrator run docs/tutorials/04-tools-and-code/pipeline.yaml
orchestrator run docs/tutorials/04-tools-and-code/pipeline.yaml -i task="a function roman(n) that converts 1-3999 to Roman numerals"
```

```console
> write [anthropic:claude-sonnet-5-5]
✓ write (9.7s)
  - fix#0/repair skipped (when: $tests.exit_code != 0)
* fix: condition met after 1 iteration(s)
> describe [anthropic:claude-sonnet-5-5]
✓ describe (5.5s)
{
  "passed": true,
  "test_summary": "15 passed in 0.01s",
  "solution_lines": 16,
  "description": "solution.py defines slugify(title), which turns a title into a URL slug. ..."
}
```

The code and tests are in the run's `workspace/` folder, and `report.md` beside it shows the
inputs, outputs and files in readable form.

:::{note}
An earlier version of this tutorial passed the repair agent only `$tests.stdout`. When pytest was
missing, the error went to `stderr`, so the agent never saw it and "fixed" correct code three times
before the loop gave up. Give agents everything they need to diagnose a failure. The run record
shows each attempt in full, so a failure like this is easy to trace.
:::

Next, in [Composing pipelines](05-composing.md), pipelines call other pipelines, including pipelines
written by an agent.
