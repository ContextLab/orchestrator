# Tutorials

Each tutorial builds one complete pipeline that does something useful, and introduces a few features
along the way. Every pipeline is in this repository under
[`docs/tutorials/`](https://github.com/ContextLab/orchestrator/tree/main/docs/tutorials). The test
suite validates them, and the outputs shown come from real runs.

| tutorial | builds | introduces |
|-|-|-|
| [1. Your first pipeline](01-first-pipeline.md) | a customer-feedback triage | agent steps, typed outputs, inputs and outputs, expressions, validation |
| [2. Checks and reviewers](02-checks.md) | a summary with verified quotes | expression checks, function checks, review checks, revision |
| [3. Parallel work and loops](03-parallel-and-loops.md) | a headline workshop with an editor | `for_each`, `until` and `$previous`, `parallel`, `when` |
| [4. Tools, workspaces and code](04-tools-and-code.md) | an agent that writes code until its tests pass | tools, tool steps, function steps, custom tools |
| [5. Composing pipelines](05-composing.md) | a translation checker, and a pipeline that an agent writes | sub-pipelines, generated pipelines, `on_error` and `$errors` |
| [6. Flow charts](06-flow-charts.md) | a clickable chart of the headline workshop | `orchestrator plot`, reading data flow |

To run the tutorials, install orchestrator (`pip install py-orc`) and clone the repository for the
pipeline files; the commands are run from its top folder:

```bash
git clone https://github.com/ContextLab/orchestrator.git
cd orchestrator
```

To run the tutorials as written, you also need an Anthropic key (each run costs a few cents at
most). To use another provider, add `-m provider:model` to any command.

```{toctree}
:hidden:

01-first-pipeline
02-checks
03-parallel-and-loops
04-tools-and-code
05-composing
06-flow-charts
```
