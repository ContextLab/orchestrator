# fact-check

The small example from the top-level README: check a claim against web sources. Every quote that
counts as evidence has been confirmed by code to appear on the fetched page.

## Steps

1. `search` (agent, fast model, `web_search`): up to 5 relevant pages, typed `[{url, title}]`.
2. `assess` (`for_each`, all 5 pages at once):
   - `read`: a **tool step** (`web_fetch`), so the page text is fetched by code and not paraphrased
     by a model
   - `judge` (agent): gives a stance (`enum[supports, refutes, irrelevant]`) and the decisive quote
3. `verdict` (agent): weighs the collected evidence.

## What the checks guarantee

`judge` has an expression check:

```yaml
- expr: $output.stance == 'irrelevant' or $output.quote in $read.text
  message: the quote must be copied exactly from the page
```

A paraphrased or invented quote is sent back to the agent, which must find the real sentence. In the
recorded run this happened once: `assess[4]` failed the check, revised, and passed. After three
failed attempts the step fails; a made-up quote cannot get through.

## Run

```bash
orchestrator run examples/fact-check/pipeline.yaml -i claim="Honey never spoils"
orchestrator run examples/fact-check/pipeline.yaml -i claim="..." -m lmstudio:qwen/qwen4-35b-a3b
```

## Recorded run (`example-run/`)

The run took 25 s and used 34k tokens (Haiku 5.5 + Sonnet 5.5). Its verdict was **mixed**:

> Honey's low moisture, high acidity and hydrogen peroxide content make it highly resistant to
> microbial spoilage ... However, the claim that it never spoils is absolute, and the refuting
> evidence notes exceptions: honey that takes on moisture can ferment ...

The quotes, each confirmed to appear verbatim on its page:

- supports: "As long as the lid stays on it and no water is added to it, honey will not go bad."
- refutes: "Sealed, dry honey rarely spoils, but three situations change that."
