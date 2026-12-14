# Orchestrator

**Pipelines of fixed steps, carried out by LLM agents, with typed and checked results.**

Orchestrator sits between ordinary code, where every step is spelled out, and open-ended agents,
where the model decides everything. You write the *process* as a short YAML pipeline: which steps
happen, in what order, which run in parallel, what repeats until a condition is met, and exactly what
each step must return. Agents do the work inside each step, with the tools that step allows, and their
answers are validated and checked before the pipeline moves on.

```yaml
name: fact-check
inputs:
  claim: string
models:
  default: anthropic:claude-sonnet-5-5
  fast: anthropic:claude-haiku-5-5

steps:
  - id: search
    model: fast
    instruction: Find up to 5 reliable web pages that bear on the claim "{{claim}}".
    inputs: {claim: $inputs.claim}
    tools: [web_search]
    output:
      pages: [{url: string, title: string}]

  - id: assess
    for_each: $search.pages          # every page...
    as: page
    max_parallel: 5                  # ...checked at the same time
    steps:
      - id: read
        tool: web_fetch              # a deterministic step: no model involved
        args: {url: $page.url}
      - id: judge
        instruction: Does this page support or refute "{{claim}}"? Quote the decisive sentence.
        inputs: {claim: $inputs.claim, page: $read.text}
        output:
          stance: enum[supports, refutes, irrelevant]
          quote: string
        check:
          - expr: $output.stance == 'irrelevant' or $output.quote in $read.text
            message: the quote must be copied exactly from the page

  - id: verdict
    instruction: Weigh the evidence and give a verdict on "{{claim}}".
    inputs: {claim: $inputs.claim, evidence: $assess}
    output:
      verdict: enum[true, false, mixed, unknown]
      explanation: string

outputs:
  verdict: $verdict
```

```bash
orchestrator run fact-check.yaml -i claim="Honey never spoils"
```

## What you get

- **Determinism where it matters.** Control flow, data flow and output structure are fixed in the
  pipeline. Steps are agents (`instruction`) or plain code (`value`, `function` and `tool` steps).
  Control flow comes from `for_each`, `until` loops, `parallel` blocks, `when` and sub-pipelines.
- **Typed results.** Every agent answer is produced under a JSON schema, using constrained decoding
  where the provider supports it, and then validated. Wrong answers are sent back to the model to
  fix, never passed downstream.
- **Checks, and no self-grading.** Steps can require expressions to hold, run Python check
  functions, or pass an independent reviewer agent. If a check fails, the agent gets the failure and
  revises. If it still fails after the allowed attempts, the step fails; a failure never counts as
  success.
- **Checked before it runs.** `orchestrator validate` catches:
  - unknown references and misspelled fields
  - placeholders that don't resolve
  - missing tools and unknown models
  - type errors in data flow

  The runtime trusts the same checker, so the validator and the runtime cannot disagree.
- **A complete record.** Every run writes an event log containing every model call, tool call,
  check, review and transcript. You can `--resume` a run after a failure without redoing finished
  steps.
- **Any model.** It supports Anthropic, OpenAI, and any OpenAI-compatible server (LM Studio, vLLM,
  Ollama, the Hugging Face router, your own GPU box). You can mix models per step and override them
  from the command line.

## Install

```bash
pip install py-orc
```

or upgrade an existing installation:

```bash
pip install --upgrade py-orc
```

To install the development version from this repository:

```bash
pip install --upgrade git+https://github.com/ContextLab/orchestrator.git
```

The package installs as `py-orc`; the Python module and the command are both `orchestrator`.
Python 3.11 or later is required. Then set a key for at least one model provider:

```bash
export ANTHROPIC_API_KEY=...  # and/or OPENAI_API_KEY, or run a local model in LM Studio
```

The [examples](https://github.com/ContextLab/orchestrator/tree/main/examples/) and the tutorials' pipelines are files in this repository; to run them,
clone it (`git clone https://github.com/ContextLab/orchestrator.git`) and run the commands from its
top folder. Some examples' agents use pandas and matplotlib: `pip install "py-orc[examples]"`.

## Use

```bash
orchestrator validate pipeline.yaml               # check without running
orchestrator show pipeline.yaml                   # print the structure and step types
orchestrator run pipeline.yaml -i topic="..."     # run; prints outputs as JSON
orchestrator run pipeline.yaml -m lmstudio:qwen/qwen4-35b-a3b   # every step on a local model
orchestrator run pipeline.yaml --resume runs/<id> # continue a failed run
orchestrator plot pipeline.yaml                   # draw the pipeline as a clickable HTML flow chart
orchestrator draft outline.md -o pipeline.yaml    # turn an outline into a pipeline
orchestrator tool new "count the words in a file" # write a tool and its tests (saved in tools/)
orchestrator tool list                            # print the built-in and saved tools
```

```python
from orchestrator import load_pipeline, run

result = run(load_pipeline("pipeline.yaml"), {"topic": "..."})
print(result.outputs, result.usage)
```

Documentation, with tutorials, is at **<https://orc.readthedocs.io>**. The full syntax is in
[docs/pipelines.md](https://orc.readthedocs.io/en/latest/pipelines.html).

## Examples

Each folder under [`examples/`](https://github.com/ContextLab/orchestrator/tree/main/examples/) contains:

- a pipeline
- its inputs
- a README explaining what its checks guarantee
- the recorded output of a real run

| example | what it shows |
|-|-|
| [fact-check](https://github.com/ContextLab/orchestrator/tree/main/examples/fact-check/) | the example above: every quoted piece of evidence is checked against the fetched page |
| [verified-report](https://github.com/ContextLab/orchestrator/tree/main/examples/verified-report/) | research report in which every quote is checked against the fetched source |
| [review-panel](https://github.com/ContextLab/orchestrator/tree/main/examples/review-panel/) | parallel reviewers critique a document; the editor's report is reviewed |
| [quiz-maker](https://github.com/ContextLab/orchestrator/tree/main/examples/quiz-maker/) | quiz questions kept only if an independent solver gets them right |
| [software-team](https://github.com/ContextLab/orchestrator/tree/main/examples/software-team/) | architect → parallel engineers → test-fix loop → review |
| [bug-fixer](https://github.com/ContextLab/orchestrator/tree/main/examples/bug-fixer/) | diagnose and patch until the (untouchable) tests pass |
| [code-review-with-tests](https://github.com/ContextLab/orchestrator/tree/main/examples/code-review-with-tests/) | findings kept only when a new test proves them |
| [structured-extraction](https://github.com/ContextLab/orchestrator/tree/main/examples/structured-extraction/) | parallel typed extraction scored against ground truth |
| [rubric-grading](https://github.com/ContextLab/orchestrator/tree/main/examples/rubric-grading/) | two graders in parallel, adjudication only when they disagree |
| [data-analysis](https://github.com/ContextLab/orchestrator/tree/main/examples/data-analysis/) | analysis code is run, and every number in the report is traced to results |
| [pipeline-builder](https://github.com/ContextLab/orchestrator/tree/main/examples/pipeline-builder/) | a description becomes a validated pipeline, which is then run |

## Development

```bash
git clone https://github.com/ContextLab/orchestrator.git
cd orchestrator
pip install -e '.[dev]'
pytest -m "not live and not network"   # fast, deterministic tests
pytest                                 # also runs live tests against available models
```

Live tests skip when their model is unavailable. They use `lmstudio:qwen/qwen4-35b-a3b` when LM Studio
is serving it, and Anthropic, OpenAI or the Hugging Face router when a key is available, either in
`ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `HF_TOKEN` or, on macOS, in the keychain items
`anthropic-api-key` / `openai-api-key` / `huggingface-token`.

The previous implementation is preserved at the git tag `legacy-final`.

## License

MIT
