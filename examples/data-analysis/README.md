# data-analysis

An analyst agent answers five stated questions about a real dataset by writing and running Python.
Its numbers are recomputed independently, a writer turns them into a report, and every number in
that report is checked against the results.

**Data.** `inputs/penguins.csv` is the Palmer penguins data (344 rows, CC0). Its source and
citation are in `inputs/SOURCE.md`. The questions, and the exact `results.json` keys they
require, are in `inputs/questions.md`. Question 5 has a known twist: pooling the species reverses
the sign of the bill-length/bill-depth correlation.

Requires `pandas` and `matplotlib` in the orchestrator's environment
(`uv pip install pandas matplotlib`), because `run_python` uses that interpreter.

## Steps
1. `data` (function): copies the CSV into the workspace and loads the questions.
2. `analysis` (agent with `run_python`, `read_file`, `list_files`): writes `results.json` and
   `figure.png`, and returns `{method, figure_caption}`.
3. `results` (tool step `read_file`): reads `results.json`.
4. `report` (agent): writes a markdown report from the results.
5. `save` (tool step `write_file`): saves `report.md`.

## What the checks guarantee
- `results_are_correct` (function check on `analysis`): recomputes every answer with the
  standard library (`csv`, `statistics`), without pandas and without the model's code. Each value
  in `results.json` must agree, to within 0.005 for correlations and 0.5 for counts and grams.
  The check also requires `figure.png` to be a real PNG image.
- `numbers_match_results` (function check on `report`): every number written in the report must
  be a value in `results.json`, up to rounding and sign. The writer cannot introduce a number of
  its own, not even a derived difference.
- A **review check** by a separate reviewer confirms that every question is answered and that
  the conclusions follow from the numbers: correct sign and strength, no causal claims. Its
  feedback goes back to the writer.

## Run
```bash
orchestrator run examples/data-analysis/pipeline.yaml
```

## From the recorded run (`example-run/`: `report.md`, `results.json`, `figure.png`)
```
> analysis [anthropic:claude-sonnet-5-5]
✓ analysis (15.6s)
> report [anthropic:claude-sonnet-5-5]
    report: 1 check(s) failed (attempt 1/4): reviewer: The numbers for Q1-Q5 all match
    results.json, and every question is answered. Three problems remain. 1. The explanation of
    the bill result is not sup ...
✓ report (41.4s)
✓ done in 57.0s, 23,213 tokens
```
> Pooling all penguins gives a weak negative correlation between bill length and bill depth
> (r = -0.24). Within each species, however, the correlation is clearly positive: 0.39 for
> Adelie, 0.65 for Chinstrap and 0.64 for Gentoo.
