# pipeline-builder

Turns a plain-language description into a working orchestrator pipeline. An agent writes the YAML
from the syntax reference, the validator and an independent reviewer check it, the new pipeline
runs on sample inputs, and problems with its outputs go back to the author.

Default description: *"Given a list of product reviews, classify each review's sentiment as
positive, negative or neutral, working on several reviews in parallel, and report the share of
positive reviews."* The `contract` input fixes the interface (`reviews` in; `labels` and
`share_positive` out). `inputs/reviews.json` holds 12 **synthetic** reviews written for this
demo. Each review was written to express a known sentiment, so its label is correct by
construction.

## Steps
1. `reference` (function): reads `docs/pipelines.md`, the complete syntax reference.
2. `samples` (function): loads the sample reviews and their labels.
3. `build` (**until** `len($assess) == 0`, at most 3 iterations):
   - `draft` (agent): writes the YAML. It sees `$previous.draft.yaml` and `$previous.assess`
     (the problems from the last trial).
   - `trial` (**sub-pipeline** `pipeline: $draft.yaml`, `on_error: null`): actually runs the
     generated pipeline on the sample reviews.
   - `assess` (function): checks the trial's outputs against the contract.
4. `score` (function): compares the trial's labels with the constructed labels and saves
   `generated.yaml`.

## What the checks guarantee
- `pipeline_problems` (function check on `draft`): `orchestrator.problems()` must report nothing.
  Every validator message goes back to the author.
- A **review check** by a separate reviewer confirms that the pipeline does what the description
  asks (including the parallel work) and has the contracted interface.
- The engine validates the pipeline again before running it. A pipeline written during a run may
  not run code: no function steps, function checks, custom or MCP tools, and none of the code tools
  (marked in [the tool reference](../../docs/tools.md)). Every other built-in tool is allowed, in
  tool steps too.
- `assess` requires that the run succeeded, that there is one valid label per review, and that
  `share_positive` equals the fraction of `positive` labels. Accuracy is measured against labels
  that no model produced.

## Run
```bash
orchestrator run examples/pipeline-builder/pipeline.yaml -i 'description=...' -i 'contract=...'
```

## From the recorded run (`example-run/generated.yaml`)
```
  > build#0/draft [anthropic:claude-sonnet-5-5]
  ✓ build#0/draft (16.6s)
  * trial: running pipeline 'review-sentiment-share'
        * classified: 12 item(s), up to 5 at a time
* build: condition met after 1 iteration(s)
✓ done in 20.4s, 15,814 tokens
"score": {"label_accuracy": 1.0, "share_positive_reported": 0.417, "share_positive_true": 0.417}
```
The generated pipeline is a `for_each` with `max_parallel: 5`. It contains one typed agent step
(`enum[positive, negative, neutral]`) and computes the share with an expression.
