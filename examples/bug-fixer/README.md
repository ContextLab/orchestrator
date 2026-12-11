# bug-fixer: repair a buggy repository without touching its tests

A small library, `inputs/repo/` (statkit: mean, median, variance, percentile, moving average,
histogram, ...), has four deliberately seeded bugs and a test suite where 8 of 17 tests fail.
Agents diagnose and patch it in a loop until the suite passes. They may not edit the tests, and
code, not a model, checks that they did not.

## Pipeline

1. `setup` (function): copy `inputs/repo` to the workspace and record a SHA-256 of every test file.
2. `baseline` (tool step, custom `run_repo_tests`): run pytest.
3. `repair` (until-loop, max 4 rounds; `when:` the baseline fails, so a passing repo is left alone):
   - `diagnose` (agent, read-only tools + `run_repo_tests`): root cause per failure, given the latest
     results (`$previous.retest`, or the baseline on round 0) and the previous patch.
   - `patch` (agent, `edit_file`): applies minimal fixes. Function check: the test files are
     byte-identical to the originals, so an edited test sends the agent back to revert it.
   - `retest` (tool step): pytest again. The loop ends when `exit_code == 0`.
4. `verify` (parallel block, no models): final pytest run; hash comparison of the tests (fails the
   run if any test changed); held-out tests; a unified diff made with `difflib`.
5. `explain` (agent, fast model): one explanation per changed function. Function check: it explains
   exactly the functions the diff changes, no more and no fewer.
6. `score` (function): compares the changed functions with `inputs/SEEDED_BUGS.md`.

## What the checks guarantee

- **The tests pass**, as reported by pytest run from a tool step, not as claimed by a model.
- **The tests were not edited**: every test file matches its original hash, and none was added or removed.
- **The fix generalizes**: `inputs/hidden_tests/` (10 tests on different data) is never shown to
  the agents and runs after the repair.
- **Score against ground truth**: the seeded functions (from `SEEDED_BUGS.md`, written when the
  bugs were planted) are compared with the functions the diff actually changed. Any extra change is listed.

## Run it

```bash
export ANTHROPIC_API_KEY=...
orchestrator run examples/bug-fixer/pipeline.yaml
orchestrator run examples/bug-fixer/pipeline.yaml -m lmstudio:qwen/qwen4-35b-a3b   # free, local
```

## From the recorded run (`example-run/`)

Default models; 29.5 s, 35,930 tokens (about US$0.08). Progress output:

```
  > repair#0/diagnose [anthropic:claude-sonnet-5-5]
  > repair#0/patch [anthropic:claude-sonnet-5-5]
* repair: condition met after 1 iteration(s)
> explain [anthropic:claude-haiku-5-5]
✓ done in 29.5s, 35,930 tokens
```

From `example-run/outputs.json` (the full diff is in `example-run/patch.diff`):

```
"tests_before": "8 failed, 9 passed",   "tests_after": "17 passed",
"tests_unchanged": true,                "hidden_tests": "10 passed",
"score": {"seeded_functions_changed": "4/4", "other_functions_changed": []}
```

`example-run/repo/` is the repaired library. The free local model (`qwen/qwen4-35b-a3b`) also
fixed 4/4 in one round in a debug run (about 25 minutes, 86k tokens).
