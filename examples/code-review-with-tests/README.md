# code-review-with-tests: keep only the review findings a test can prove

LLM code reviewers produce plausible-sounding false alarms. This demo makes every suspected bug
earn its place: a reviewer proposes it, another agent writes a pytest test that should fail if
the bug is real, the test runs against the unmodified code, and **code** (not a model) decides
from pytest's own record whether the finding is confirmed.

The input, `inputs/target.py`, is a synthetic module of eight small utility functions. Four
contain bugs seeded on purpose (`inputs/SEEDED_BUGS.md`); `inputs/reference_fixed.py` is the same
file with exactly those four bugs corrected. Agents never see either of those two files.

## Pipeline

1. `regions` (function): copy `target.py` into the workspace and split it into one region per function.
2. `reviews` (for_each, `max_parallel: 4`, fast model): one reviewer per function proposes typed
   findings `{function, title, description, trigger, expected}`.
3. `findings` (value): flatten the lists.
4. `verified` (for_each, `max_parallel: 3`): runs the sub-pipeline `verify_finding.yaml` per finding:
   - `test` (agent): writes one pytest test asserting the documented behaviour, and predicts the
     exception pytest will record if the bug is real. A function check rejects tests that don't
     parse, don't call the named function, redefine target functions, or use mocks/skips/forced
     failures. A **review check** (separate reviewer) approves the test only if each expected value
     is what the docstring promises, so a wrong expectation can't "prove" a bug.
   - `save` (tool `write_file`), then `result` (custom tool): run that single test on the unmodified code.
   - `verdict` (function `judge`): **confirmed** only if pytest collected exactly one test, nothing
     failed outside the test body, and the body failed with the predicted exception type.
5. `report` (function): writes `report.md` with confirmed findings, their tests, and rejected ones.
6. `score` (function): compares the confirmed findings with `SEEDED_BUGS.md`.

## What the checks guarantee

- Every confirmed finding comes with a test that really fails on the shipped code, in the way its
  author predicted before running it. A model's claim alone never confirms anything.
- Scoring is independent of the models: a seeded bug counts as found only if a confirmed finding
  names its function **and** that finding's test passes on `reference_fixed.py`. So the test
  detects that specific bug, not something else.
- Limits, stated honestly: the reference differs from the target only in the seeded bugs, so a
  confirmed test that still fails on the reference points to either an unseeded bug or a test
  whose expectation is wrong; the score lists those separately as `confirmed_not_explained`
  rather than guessing. "Fails for the stated reason" is checked through the exception type,
  not by reading the assertion's meaning.

## Run it

```bash
export ANTHROPIC_API_KEY=...
orchestrator run examples/code-review-with-tests/pipeline.yaml
# free local debugging run (one model for every step):
orchestrator run examples/code-review-with-tests/pipeline.yaml -m lmstudio:qwen/qwen4-35b-a3b
```

## From the recorded run (`example-run/`)

Default models; 31.1 s, 52,767 tokens (about US$0.09). Haiku made 8 reviews and found 4 suspected
bugs. Sonnet wrote one test per finding, and each test was approved by the reviewer:

```
"report": {"path": "report.md", "confirmed": 4, "rejected": 0},
"score": {"seeded_bugs_found": "4/4", "confirmed_explained_by_seeded_bugs": 4,
          "confirmed_not_explained": []}
```

`example-run/report.md` has each confirmed finding, the pytest evidence and its test (also in
`example-run/findings/`). Nothing was rejected in this run, so the rejection path is not shown
there. A debug run on the local qwen model, made before the review check existed, shows why the
scoring is independent. It confirmed 6 findings. One of them was a `merge_intervals` test whose
second assertion expected `[(1, 7)]` for intervals that don't touch: it failed on the buggy code
*and* on the reference, so the score reported it under `confirmed_not_explained` rather than
counting it. (Two other confirmations from that run exposed a real `isdigit()` edge case in
`luhn_valid` and an unstated whitespace rule in `truncate_words`. Both decoys were then tightened
so that they are correct as documented.)
