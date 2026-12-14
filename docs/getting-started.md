# Getting started

## Install

Orchestrator needs Python 3.11 or newer.

```bash
pip install py-orc
```

or upgrade an existing installation:

```bash
pip install --upgrade py-orc
```

To install the development version from the repository:

```bash
pip install --upgrade git+https://github.com/ContextLab/orchestrator.git
```

The package installs as `py-orc`; the Python module and the command are both `orchestrator`.

The [tutorials](tutorials/index.md) and [examples](examples.md) run pipelines that are files in the
repository. To follow them, clone it and run their commands from its top folder:

```bash
git clone https://github.com/ContextLab/orchestrator.git
cd orchestrator
```

Optional extras:

| extra | what it adds |
|-|-|
| `examples` | pandas and matplotlib, which the data-analysis example's agent uses |
| `dev` | pytest and ruff, for running the tests, with pillow and aiosmtpd (the image tests draw real images; the notify tests run a real SMTP server) |
| `docs` | Sphinx and its extensions, for building this documentation |
| `build` | pytest, which runs the tests that `orchestrator draft` and `orchestrator tool new` write (installed on first use) |
| `documents`, `data`, `stats`, `plot`, `notebooks`, `browser`, `images`, `audio`, `video`, `hf`, `embeddings`, `devices`, `mcp`, `research` | the libraries behind one category of tools |
| `video-local` | the libraries `generate_video` needs with `model="local"` (Wan 2.2 5B on an Apple or CUDA GPU: diffusers, torch, transformers and others) |
| `all` | the libraries of every tool category above, `video-local` included (which covers `examples` too); not `dev`, `docs` or `build` |

To install one, run for example `pip install "py-orc[examples]"`.

Tool libraries are installed on demand: the first time a tool needs one, Orchestrator installs it
(with [snoozy](https://github.com/ContextLab/snoozy)) and prints a line to standard error. To turn
this off, set `ORCHESTRATOR_AUTO_INSTALL=0` or call `orchestrator.set_autoinstall(False)`; a tool that
needs a missing library then fails with the `pip install "py-orc[extra]"` command to run.

## Choose a model

Each step's model is written `provider:model`. Set a key for at least one provider:

```bash
export ANTHROPIC_API_KEY=...      # anthropic:claude-haiku-5-5, anthropic:claude-sonnet-5-5, ...
export OPENAI_API_KEY=...         # openai:gpt-6-luna, ...
export HF_TOKEN=...               # hf:Qwen/Qwen3-235B-A22B-Instruct-2507, ... (Hugging Face router)
```

To use a local model without a key, run [LM Studio](https://lmstudio.ai), [Ollama](https://ollama.com)
or [vLLM](https://docs.vllm.ai) and use the `lmstudio:`, `ollama:` or `vllm:` provider. See
[Models and providers](models.md) for all the options, including your own servers.

## Write a pipeline

Save this as `hello.yaml`:

```yaml
name: hello
inputs:
  topic: string
models:
  default: anthropic:claude-haiku-5-5
steps:
  - id: facts
    instruction: Give three surprising, true facts about {{topic}}.
    inputs: {topic: $inputs.topic}
    output:
      facts: [string]
outputs:
  facts: $facts.facts
```

The pipeline has one input and one step. The step's `output` says the answer must be an object
holding a list of strings, and the pipeline's `outputs` pass that list on.

## Check it, then run it

```bash
orchestrator validate hello.yaml
orchestrator run hello.yaml -i topic=octopuses
```

`validate` finds mistakes without calling a model. For example, if you write `$fact.facts`, it
reports that `fact` is not a step. `run` prints its progress, then the outputs as JSON:

```console
Running 'hello' → runs/20261210-090000-hello-1a2b
> facts [anthropic:claude-haiku-5-5]
✓ facts (2.1s)
✓ done in 2.1s, 412 tokens
{
  "facts": ["Octopuses have three hearts ...", "...", "..."]
}
```

To run every step on another model without editing the file, add `-m`:

```bash
orchestrator run hello.yaml -i topic=octopuses -m lmstudio:qwen/qwen4-35b-a3b
```

## What a run leaves behind

Each run writes a folder under `runs/`:

- `events.jsonl` records every step, model call, tool call, check and agent transcript.
- `outputs.json` holds the pipeline's outputs.
- `report.md` shows the inputs and outputs in readable form (`--pdf` also writes `report.pdf`).
- `workspace/` holds files the agents wrote.

If a run fails, `orchestrator run hello.yaml --resume runs/<folder>` reruns it and reuses every step
that already finished with the same inputs.

## Next

Work through the [tutorials](tutorials/index.md). Each one builds a pipeline that does something
useful and introduces a few features. The [pipeline reference](pipelines.md) covers the full syntax.
