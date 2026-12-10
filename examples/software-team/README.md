# software-team: a team of agents writes a Python package from a spec

Give the pipeline a short spec (`inputs/spec.md`: **durationkit**, a parser, formatter and
normalizer for ISO 8601 durations such as `P3Y6M4DT12H30M5S`, with a small CLI). A team of agents
designs, writes, integrates and reviews the package. The pipeline fixes the process; whether the
result works is decided by pytest, not by the agents.

## Pipeline

1. `spec` (function): read the spec file.
2. `design` (architect agent): typed list of modules `{path, responsibility, public_interface,
   depends_on, test_path}` plus an acceptance test plan. Checks: a function check (paths inside the
   package, `__init__.py` present, dependencies resolve, no duplicates) and a **review check**: an
   independent reviewer approves only if every behaviour in the spec is assigned to a module.
3. `build` (**parallel block**):
   - `modules` (for_each, `max_parallel: 3`): one engineer per module writes the module and its own
     unit tests. Function check: both files exist and parse, and the test file has tests.
   - `acceptance`: a separate QA agent writes `tests/acceptance/` from the spec (and the architect's
     spec-derived plan) only. It never sees the design's interfaces or any code. Function check:
     at least 20 tests, no mocks.
4. `frozen` (function): SHA-256 of the acceptance tests.
5. `integrate` (until-loop, max 5): `tests` (tool step, pytest) runs every round; `fix` (agent)
   runs only from round 2 on (`when: $previous is not None`) and gets `$previous.tests.output`.
   Function check on the fixer: the acceptance tests are byte-identical to the frozen copy.
6. `review` (reviewer model): an independent critique of the package against the spec.
7. `final` (function): re-runs the whole suite and the acceptance tests alone, re-checks the
   hashes, and fails the run unless everything passes.

## What the checks guarantee

- **The package passes its tests**: pytest is run by a tool step and by the final function step,
  never reported by a model.
- **It passes tests its authors did not write**: the acceptance tests come from a separate agent
  working from the spec, and nobody can weaken them afterwards (hash check on every fix and at the end).
- What is *not* guaranteed: that the acceptance tests cover the spec completely. That's why the
  independent review lists remaining issues, and those are reported, not hidden.

## Run it

```bash
export ANTHROPIC_API_KEY=...
orchestrator run examples/software-team/pipeline.yaml
orchestrator run examples/software-team/pipeline.yaml -i spec_file=/path/to/other-spec.md -i package=mypkg
```

The package is written to the run's `workspace/` (copied to `example-run/workspace/`).

## From the recorded run (`example-run/`)

Default models; 161.5 s, 215,722 tokens (about US$0.77). The architect designed 8 modules,
engineers built them 3 at a time, and the acceptance author wrote 184 tests. Round 1 of
`integrate` showed 1 failure: a unit test with a wrong expected value. Round 2's fixer corrected
that test, which the spec contradicted, and left the frozen acceptance tests alone.

```
  - integrate#0/fix skipped (when: $previous is not None)
* integrate: condition met after 2 iteration(s)
✓ done in 161.5s, 215,722 tokens

"all_tests": "396 passed",  "acceptance_tests": "184 passed",  "integration_rounds": 2,
"review": {"verdict": "major_issues", "issues": [{"severity": "major", "file": "durationkit/normalize.py",
  "description": "`normalize` carries minutes with float arithmetic ... `PT125.3S` -> `PT2M5.299999999999997S` ..."}, ...]}
```

The reviewer's major issue is real (`python -m durationkit normalize PT125.3S` prints
`PT2M5.299999999999997S`), and none of the 396 tests catch it. Passing tests are a floor, not a
proof, and the independent review earns its place in the pipeline.
