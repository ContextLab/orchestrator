# Command line

```text
orchestrator run PIPELINE [options]     run a pipeline and print its outputs as JSON
orchestrator validate PIPELINE...       check pipelines without running them
orchestrator show PIPELINE              print a pipeline's steps and their types
```

## run

| option | meaning |
|-|-|
| `-i name=value` | an input. The value is parsed as YAML, so `-i n=3` gives an integer and `-i 'xs=[1, 2]'` a list. `-i name=@file` reads the value from a file. Repeat for several inputs. |
| `--inputs-file FILE` | inputs from a YAML or JSON file |
| `-m alias=provider:model` | use this model for an alias, such as `-m fast=lmstudio:qwen/qwen4-35b-a3b` |
| `-m provider:model` | use this model for every step |
| `--runs-dir DIR` | where run folders go (default `runs/`) |
| `--workspace DIR` | the agents' working directory (default `<run folder>/workspace`) |
| `--resume RUN_DIR` | rerun in an earlier run's folder, reusing steps whose definition and inputs are unchanged |
| `--quiet` | no progress output |

The exit status is 0 on success, 1 if the run failed (the failing step's path and the location of its
record are printed), and 2 if the pipeline is invalid.

## validate

`orchestrator validate a.yaml b.yaml` prints `ok` or the list of problems for each file, and exits
with status 1 if any file has problems. Sub-pipeline files and Python helpers are checked too.

## show

`orchestrator show pipeline.yaml` prints the pipeline's inputs, its step tree (with each loop's
condition, each `when`, and each agent step's output type) and its outputs:

```text
headline-workshop: Draft headlines for several articles in parallel, refining each until an editor approves.
inputs:
  articles: list[string]
steps:
  headlines: for each article in $inputs.articles (max_parallel=4)
    refine: repeat until $edit.approved (max 3)
      draft: agent → string
      edit: agent → {approved: boolean, notes: string}
  extras: in parallel  [when len($inputs.articles) > 1]
    theme: agent → string
    best: agent → integer
```
