# orchestrator

**Pipelines of fixed steps, carried out by LLM agents, with typed and checked results.**

Orchestrator sits between ordinary code, where every step is spelled out, and open-ended agents,
where the model decides everything. You write the *process* as a short YAML pipeline: which steps
happen, in what order, which run in parallel, what repeats until a condition is met, and exactly what
each step must return. Agents do the work inside each step, with only the tools that step allows.
Their answers are validated and checked before the pipeline moves on.

```yaml
name: triage-feedback
inputs:
  feedback: string
models:
  default: anthropic:claude-haiku-5-5
steps:
  - id: triage
    instruction: Read this customer feedback and file it. {{feedback}}
    inputs: {feedback: $inputs.feedback}
    output:
      category: enum[bug, feature_request, praise, question, other]
      urgency: {type: integer, description: 1 (can wait) to 5 (fix today)}
outputs:
  urgent: $triage.urgency >= 4
```

```console
$ orchestrator run triage.yaml -i feedback="The export button stopped working and I present in two hours!"
{"urgent": true}
```

## What you get

Determinism where it matters
: Control flow, data flow and output types are fixed in the pipeline. Steps are agents
  (`instruction`) or plain code (`value`, `function` and `tool` steps). Control flow comes from
  `for_each`, `until` loops, `parallel` blocks, `when` and sub-pipelines.

Typed results
: Every agent answer is produced under a JSON schema, using constrained decoding where the provider
  supports it, and then validated. Wrong answers go back to the model to fix and are never passed on.

Checks instead of self-grading
: Steps can require expressions to hold, run Python check functions, or pass an independent reviewer
  agent. A failed check sends the agent back to revise. If the step still fails after the allowed
  attempts, the step fails.

Checked before it runs
: `orchestrator validate` catches unknown references, misspelled fields, placeholders that don't
  resolve, unknown tools and models, and type errors in data flow.

A complete record
: Every run writes an event log containing every model call, tool call, check, review and transcript.
  A failed run can be resumed without redoing the steps that finished.

Any model
: It works with Anthropic, OpenAI and any OpenAI-compatible server, such as LM Studio, vLLM,
  Ollama, the Hugging Face router or your own GPU server, and you can mix models from step to step.

```{toctree}
:maxdepth: 2
:caption: Start here

getting-started
tutorials/index
examples
```

```{toctree}
:maxdepth: 2
:caption: Reference

pipelines
tools
models
cli
api
```
