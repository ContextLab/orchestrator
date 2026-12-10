# 1. Your first pipeline

In this tutorial you build a pipeline that reads a piece of customer feedback, files it into a
category with an urgency score, and drafts a reply. You will learn how agent steps, typed outputs,
inputs, outputs and expressions fit together.

## The pipeline

```{literalinclude} 01-first-pipeline/pipeline.yaml
:language: yaml
```

### Inputs

`inputs:` declares what the pipeline needs from whoever runs it: here, one string called `feedback`.
Inside the pipeline, it is `$inputs.feedback`.

### Models

`models:` names the models the pipeline uses. Agent steps that don't name a model use `default`.

### Steps

Each step has an `id`. A step with an `instruction` is an **agent step**: a model carries out the
instruction and must answer with a value of the step's `output` type.

- `inputs:` binds names to values for this step. `$inputs.feedback` is an **expression**, because it
  starts with `$`.
- `{{feedback}}` in the instruction inserts that input. Only the step's own inputs can appear in
  `{{ }}`, so every value an agent sees is visible in the pipeline file.
- `output:` is the answer's type. Here it is an object with three fields:
  - `category` must be one of five words, written `enum[...]`.
  - `urgency` is an integer, with a description that the model sees.
  - `summary` is a string.

The second step, `reply`, receives the whole result of the first step as `$triage` and uses its
fields in the instruction: `{{triage.category}}`. Its output type is a plain `string`.

### Outputs

`outputs:` are expressions evaluated after the last step. `$triage.urgency >= 4` turns the agent's
number into a yes-or-no flag, without involving a model.

## Validate it

```bash
orchestrator validate docs/tutorials/01-first-pipeline/pipeline.yaml
```

Validation checks every reference and type before anything runs. Try breaking the pipeline:

- Change `$triage.urgency` to `$triage.urgent`, and validation reports that the object has no field
  `urgent` and lists the fields it does have.
- Change `{{feedback}}` to `{{text}}`, and it reports that `text` is not one of the step's inputs.

## Run it

```bash
orchestrator run docs/tutorials/01-first-pipeline/pipeline.yaml \
  -i feedback="The export button has done nothing since yesterday's update and I have a board meeting in two hours!"
```

```console
> triage [anthropic:claude-haiku-5-5]
✓ triage (3.7s)
> reply [anthropic:claude-haiku-5-5]
✓ reply (1.9s)
✓ done in 5.6s, 1,268 tokens
{
  "category": "bug",
  "urgent": true,
  "summary": "The export button stopped working after yesterday's update, and the customer has a board meeting in two hours and needs it fixed urgently.",
  "reply": "Hi there, thanks so much for flagging this, and I'm sorry the export button stopped working after yesterday's update ..."
}
```

`category` was guaranteed to be one of the five allowed values, and `urgency` to be an integer.
If the model had answered with anything else, the answer would have been sent back with the problem
listed, and the model asked again.

## From Python

```python
from orchestrator import load_pipeline, run

result = run(load_pipeline("docs/tutorials/01-first-pipeline/pipeline.yaml"),
             {"feedback": "Love the new dark mode!"})
print(result.outputs["category"], result.usage)
```

## What you learned

- An agent step is an instruction, its inputs and an output type.
- `$name` expressions connect steps, and `{{name}}` places a step's inputs in its instruction.
- `orchestrator validate` finds mistakes before any model is called.

Next, in [Checks and reviewers](02-checks.md), you make sure an answer is *right*, not only
well-formed.
