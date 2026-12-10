# 3. Parallel work and loops

In this tutorial you write headlines for several articles at once. Each headline is drafted and
edited in a loop until a strict editor approves it. Two follow-up questions then run side by side,
but only when there is more than one article.

## The pipeline

```{literalinclude} 03-parallel-and-loops/pipeline.yaml
:language: yaml
```

## for_each: one item at a time, or many at once

`for_each: $inputs.articles` runs the step's `steps` once for each article. Inside, the current
article is `$article` (named by `as:`) and its position is `$index`. With `max_parallel: 4`, up to
four articles are worked on at once. The result is a list in the same order as the input, however
the work was scheduled.

What each item contributes is the value of its last step, unless `collect:` says otherwise. Steps
inside the body can see everything outside it, but steps outside see only the result: here,
`$headlines`.

## until: repeat until a condition holds

`refine` repeats its two steps, `draft` and `edit`, until `$edit.approved` is true.

- `$previous` holds the previous iteration's step values, so `$previous.edit.notes` is the editor's
  feedback on the last draft. On the first iteration `$previous` is `null`, and field access on
  `null` gives `null`, so no special case is needed.
- `$iteration` counts iterations from 0.
- `max_iterations` is required: loops always stop.
- `on_exhausted: continue` keeps the last draft and records a warning when the limit is reached. The
  default, `fail`, stops the run instead.

The `collect` expression builds the loop's value from its last iteration:

```yaml
collect: "{'headline': $draft, 'rounds': $iteration + 1, 'approved': $edit.approved}"
```

## parallel and when

`extras` is a `parallel` block: `theme` and `best` run at the same time, so neither can refer to the
other. Afterwards each is available by its own id (`$theme`, `$best`). `when:` skips the whole block,
leaving both values `null`, if there is only one article.

The `best` output then uses an agent's answer as a list index, in plain expression syntax:

```yaml
best: "$headlines[$best].headline if $best is not None else None"
```

## Run it

```bash
orchestrator run docs/tutorials/03-parallel-and-loops/pipeline.yaml \
  -i 'articles=["City council votes 7-2 to turn the downtown parking garage into 200 units of affordable housing, with construction starting next spring.", "A local bakery owner, 81, is retiring after 52 years and handing the business to two long-time employees rather than selling it to a chain."]'
```

```console
* headlines: 2 item(s), up to 4 at a time
    > headlines[0]/refine#0/draft [anthropic:claude-haiku-5-5]
    > headlines[1]/refine#0/draft [anthropic:claude-haiku-5-5]
    ...
  > extras/theme [anthropic:claude-haiku-5-5]
  > extras/best [anthropic:claude-haiku-5-5]
✓ done in 6.0s, 3,742 tokens
{
  "headlines": [
    {"headline": "City Council Approves 200 Affordable Units in Downtown Parking Garage", "rounds": 1, "approved": true},
    {"headline": "81-Year-Old Bakery Owner Retires After 52 Years, Hands Shop to Employees", "rounds": 1, "approved": true}
  ],
  "best": "81-Year-Old Bakery Owner Retires After 52 Years, Hands Shop to Employees",
  ...
}
```

Progress lines show each step's full path. `headlines[1]/refine#0/draft` is the `draft` step, in
iteration 0 of `refine`, for article 1. The same paths appear in `events.jsonl`.

In this run the editor approved both headlines on the first try. To see the loop at work, make the
editor stricter, for example by requiring at most 8 words, and run it again.

Next, in [Tools, workspaces and code](04-tools-and-code.md), agents work with files and run programs.
