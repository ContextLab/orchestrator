# 6. Seeing a pipeline as a flow chart

A pipeline file says exactly what happens, but a long one is easier to understand as a picture.
`orchestrator plot` draws any pipeline as a flow chart in a single HTML file that works offline. Click
any step to see everything about it.

```bash
orchestrator plot docs/tutorials/03-parallel-and-loops/pipeline.yaml -o headlines.html
open headlines.html        # or double-click it; nothing else is needed
```

This is that chart, for the headline workshop from [tutorial 3](03-parallel-and-loops.md). Click a step:

<iframe class="chart" src="../_static/charts/tutorial-03.html" title="Flow chart of the headline workshop"
  style="width:100%;height:620px;border:1px solid var(--color-background-border);border-radius:12px"></iframe>

<p><a href="../_static/charts/tutorial-03.html">Open the chart on its own page</a></p>

## Reading the chart

The pipeline runs from top to bottom along the track.

- **Round stations** are steps a model carries out (agent steps). They show the type of answer the
  model must give, plus how many checks it must pass and which tools it may use.
- **Square stations** are plain code: `value`, `function` and `tool` steps. They do the same thing
  every time.
- **Ringed stations** run another pipeline. When the pipeline is a file, "show the steps of ..." opens
  its own chart in place. A pipeline that an agent writes during the run cannot be drawn ahead of time.
- **Bands** hold the steps of a block:
  - a dashed band, marked ↺, repeats until its condition holds (`until`)
  - a band with a stacked edge runs once for each item (`for_each`)
  - an outlined band with side-by-side lanes runs its steps at the same time (`parallel`)
- **"only if ..."** above a step is its `when` condition.

## Following the data

Selecting a step dims everything except the step itself, the steps it **reads from** and the steps
that **use** its result. In the chart above, select `edit`: it reads `draft` (the headline to judge)
and `headlines` (because `$article` is the current item of that loop), and the `refine` loop uses it
to decide when to stop.

The details panel lists the step's instruction, inputs, output type, model, tools and checks, with
links to the steps it is connected to. The address of the page changes to `#edit`, so you can link
straight to a step, for example in a code review or a lab notebook.

## Check what a drafted pipeline does

Charts are most useful for pipelines you did not write line by line, such as one from
[`orchestrator draft`](../cli.md#draft):

```bash
orchestrator draft outline.md -o pipeline.yaml
orchestrator plot pipeline.yaml        # writes pipeline.html
```

Before you run the pipeline, look at the chart. Does every item of your outline have a step? Do loops
stop where you expect? Is any step reading data it should not need? Then click the agent steps and read
their instructions: that is what each model will be told.

Every [example](../examples.md) has its chart linked from the examples page.
