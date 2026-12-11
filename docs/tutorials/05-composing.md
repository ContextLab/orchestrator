# 5. Composing pipelines

Pipelines can run other pipelines. In this tutorial you reuse a translation-checking pipeline for
several languages, then have an agent write a new pipeline, which is validated and run. If it fails
when run, the error goes back to the agent that wrote it.

## A reusable pipeline

```{literalinclude} 05-composing/translate.yaml
:language: yaml
```

`translate.yaml` checks a translation by translating it back. It is an ordinary pipeline that you can
run on its own. The parent pipeline uses it once per language.

## The parent pipeline

```{literalinclude} 05-composing/pipeline.yaml
:language: yaml
```

### Sub-pipeline files

```yaml
- id: one
  pipeline: translate.yaml
  inputs: {text: $inputs.text, language: $language}
```

- The path is relative to the parent file.
- The step's value is the sub-pipeline's `outputs`.
- The file is validated together with the parent, so a wrong input name or a missing required input
  is caught before anything runs.
- A sub-pipeline uses its own `models:` first, and fills in any alias it lacks from the parent's.

### Pipelines written during a run

```yaml
- id: trial
  pipeline: $design.yaml
  on_error: "null"
```

When `pipeline:` is an expression, the YAML comes from an earlier step, here an agent's answer.
It is checked twice:

- by the `design` step's function check, `orchestrator.problems`, which sends any validation errors
  back to the author
- again just before it runs

A pipeline written during a run **may not run code on your machine**. Function steps, function
checks, custom tools and every code tool (`shell`, `run_python`, `http_request` and others) are
refused, and the restriction also applies to any
pipeline it starts. That way a model that writes a pipeline cannot use it to run commands.

### Failure as feedback: on_error and $errors

`on_error: "null"` means a failure of `trial` doesn't stop the run: its value becomes `null`, and
`$errors.trial` holds the error message. The loop repeats until `$errors.trial is None`, and the
`design` step receives `$errors.trial` as `error`. If a generated pipeline validates but fails when
run, the agent learns why and tries again.

The `reference` function step gives the author the full syntax reference. Without it, a model guesses
at the syntax: in a run without the reference, the author wrote three invalid pipelines in a row.

## Run it

```bash
orchestrator run docs/tutorials/05-composing/pipeline.yaml \
  -i text="The early bird catches the worm, but the second mouse gets the cheese."
```

```console
* translations: 2 item(s), up to 2 at a time
  * translations[0]/one: running pipeline 'translate'
  ...
  > build#0/design [anthropic:claude-sonnet-5-5]
  ✓ build#0/design (2.4s)
  * build#0/trial: running pipeline 'word-count'
* build: condition met after 1 iteration(s)
{
  "translations": [
    {"translation": "L'avenir appartient à celui qui se lève tôt, mais c'est la deuxième souris qui obtient le fromage.", "faithful": true, ...},
    {"translation": "早起きは三文の徳、しかし二番目のネズミがチーズを手に入れる。", "faithful": true, ...}
  ],
  "generated": {
    "yaml": "name: word-count\n...",
    "outputs": {"words": 13}
  }
}
```

The agent wrote a valid pipeline (`word-count`) on its first attempt. It counts with a value step,
`len([w for w in split($inputs.text) ...])`, so running it calls no model, and it returned 13, which
is correct. (An earlier version of this tutorial asked for the count to be done by an agent step.
Counting is exact work: give it to code, and give models only what needs judgement or language.)

## Where to go from here

- The [examples](../examples.md) are larger pipelines built from these pieces, each with a recorded
  run.
- The [pipeline reference](../pipelines.md) lists every key, type and expression function.
- [Models and providers](../models.md) shows how to use local models and your own servers.
