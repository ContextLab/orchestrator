# Examples

Each example is a complete pipeline in
[`examples/`](https://github.com/ContextLab/orchestrator/tree/main/examples). Every folder holds:

- the pipeline and its inputs
- a README explaining what its checks guarantee
- `example-run/`, the record of a real run (outputs, produced files and the full event log)

The examples' claims are checked by code wherever possible: quotes against fetched pages, tests that
actually run, and scores against ground truth the models never see.

To run one, install orchestrator (`pip install py-orc`), clone the repository and run from its top
folder:

```bash
git clone https://github.com/ContextLab/orchestrator.git
cd orchestrator
orchestrator run examples/<name>/pipeline.yaml
```

Each example also has a clickable [flow chart](tutorials/06-flow-charts.md), linked after its
description.

## Research and writing

[fact-check](https://github.com/ContextLab/orchestrator/tree/main/examples/fact-check)
: Checks a claim against web sources. A tool step fetches each page, and a quote only counts as
  evidence if it appears on that page.
  <a href="_static/charts/fact-check.html">Flow chart</a>.

[verified-report](https://github.com/ContextLab/orchestrator/tree/main/examples/verified-report)
: Researches a question and writes a cited report. Code confirms every supporting quote is in the
  fetched page, drops sources it cannot verify, and checks that every citation points to a verified
  source. In the recorded run, 25 quotes from 5 sources were verified, and 4 blocked pages were
  dropped.
  <a href="_static/charts/verified-report.html">Flow chart</a>.

[review-panel](https://github.com/ContextLab/orchestrator/tree/main/examples/review-panel)
: Four reviewers critique a document in parallel, each through a different lens, and an editor
  merges their critiques into a prioritised plan. Every critique quotes the document exactly. Against
  a draft with 11 seeded problems, the panel caught all 11.
  <a href="_static/charts/review-panel.html">Flow chart</a>.

[quiz-maker](https://github.com/ContextLab/orchestrator/tree/main/examples/quiz-maker)
: Writes a reading quiz from a text and keeps only questions whose answer is backed by a verbatim
  quote and that an independent solver, which never sees the key, answers the same way.
  <a href="_static/charts/quiz-maker.html">Flow chart</a>.

## Software

[software-team](https://github.com/ContextLab/orchestrator/tree/main/examples/software-team)
: An architect designs a package from a spec. Engineers write its modules in parallel while another
  agent writes acceptance tests from the spec alone. A loop fixes failures until every test passes,
  and a reviewer critiques the result. The recorded run built an 8-module package with 396 passing
  tests, and the reviewer still found a real bug that no test caught.
  <a href="_static/charts/software-team.html">Flow chart</a>.

[bug-fixer](https://github.com/ContextLab/orchestrator/tree/main/examples/bug-fixer)
: Diagnoses and patches a library with four seeded bugs until its tests pass. Test files must stay
  byte-identical, and held-out tests the agents never see must also pass.
  <a href="_static/charts/bug-fixer.html">Flow chart</a>.

[code-review-with-tests](https://github.com/ContextLab/orchestrator/tree/main/examples/code-review-with-tests)
: Reviewers propose bugs. Each one counts only if an agent writes a test that fails on the code
  under review, for the predicted reason, as judged by code from pytest's own record.
  <a href="_static/charts/code-review-with-tests.html">Flow chart</a>.

## Data

[structured-extraction](https://github.com/ContextLab/orchestrator/tree/main/examples/structured-extraction)
: Extracts typed records from 20 raw arXiv pages in parallel and scores them against arXiv metadata
  the model never sees. Every field was correct in the recorded run.
  <a href="_static/charts/structured-extraction.html">Flow chart</a>.

[rubric-grading](https://github.com/ContextLab/orchestrator/tree/main/examples/rubric-grading)
: Two graders score each submission in parallel, and an adjudicator runs only when they disagree.
  The final grades are compared with hidden reference tests, giving r = 0.79 in the recorded run.
  <a href="_static/charts/rubric-grading.html">Flow chart</a>.

[data-analysis](https://github.com/ContextLab/orchestrator/tree/main/examples/data-analysis)
: An analyst agent answers questions about a real dataset by writing and running Python. Its numbers
  are recomputed independently, and every number in the final report is checked against them.
  <a href="_static/charts/data-analysis.html">Flow chart</a>.

## Pipelines that write pipelines

[pipeline-builder](https://github.com/ContextLab/orchestrator/tree/main/examples/pipeline-builder)
: Turns a plain-language description into a working pipeline. The validator and a reviewer check it,
  it runs on sample inputs with known answers, and problems go back to the author.
  <a href="_static/charts/pipeline-builder.html">Flow chart</a>.
