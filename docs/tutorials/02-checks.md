# 2. Checks and reviewers

A typed answer can still be wrong. In this tutorial you summarize a text in a fixed number of points,
each backed by a quote, and add three kinds of checks:

- an expression that counts the points
- a Python function that confirms every quote really appears in the text
- an independent reviewer that judges whether the summary is fair and complete

When a check fails, the agent is told what failed and revises its answer.

## The pipeline

```{literalinclude} 02-checks/pipeline.yaml
:language: yaml
```

with this check function in `helpers.py`, next to the pipeline:

```{literalinclude} 02-checks/helpers.py
:language: python
```

## The three checks

Checks run after the answer has passed type validation. Inside a check, `$output` is the answer.

`expr`
: An expression that must be true. `message` is what the agent is told if it is not.

`function`
: `helpers.py:quotes_are_verbatim` is called with the answer as its first argument and the check's
  `inputs` as keyword arguments. It returns a list of problems, where an empty list means it passed.
  A model cannot talk its way past code: a paraphrased quote fails.

`review`
: A separate agent reads the answer (`{{output}}`) and replies `{approved, feedback}`. It has its own
  conversation and never sees the author's reasoning. It uses the `reviewer` model alias, here a
  different model from the author's.

`max_attempts: 3` allows up to three rounds. In each round, the problems from every failing check go
back to the author in the same conversation. If the checks still fail after the last round, the step
fails; it never passes along an answer that failed.

## Run it

The folder includes a short text about octopuses. Pass a file as an input with `@`:

```bash
orchestrator run docs/tutorials/02-checks/pipeline.yaml -i text=@docs/tutorials/02-checks/octopus.txt
```

```console
> summary [anthropic:claude-sonnet-5-5]
    summary: 1 check(s) failed (attempt 1/3): reviewer: Each of the three points is a fair reading of its quote. However, the points do not cover the text's last main idea: octopuses change colour and textu...
    summary: 1 check(s) failed (attempt 2/3): reviewer: Point 1 goes beyond its quote. The quote only says 'Octopuses have three hearts and blue blood.' The point adds that two hearts serve the gills, that ...
✓ summary (24.1s)
```

In this real run, the reviewer rejected two drafts:

- The first left out one of the text's main ideas.
- In the second, a point claimed more than its quote supported.

The third draft passed all three checks:

```json
{
  "point": "Octopuses change colour and texture almost instantly using chromatophores, despite being thought to be colour-blind.",
  "quote": "Octopuses also change colour and texture in a fraction of a second, using cells called chromatophores, even though they are thought to be colour-blind."
}
```

Every round is in the run's `events.jsonl`, including the reviewer's full feedback (`review` events)
and each failed attempt (`checks_failed` events).

## Choosing a check

- Prefer code when the property can be checked mechanically, such as counts, quotes, numbers,
  formats, or whether tests pass.
- Use a reviewer for qualities only a reader can judge. Give the reviewer what it needs (here, the
  full `text`) and a sharp approval rule.
- Give the reviewer a different model from the author where you can, so its judgement is
  independent.

Next, in [Parallel work and loops](03-parallel-and-loops.md), you run many agents at once and repeat
work until it is good enough.
