# verified-report

Researches a question on the web and writes a short markdown report in which every citation points
at a source whose supporting quotes were found, by code, in the text that the pipeline itself
fetched. The model never reports what a page says: a `web_fetch` tool step records the page, and
quotes are checked against that record.

## Steps

1. `gather` (until-loop, up to 3 rounds): a fast agent searches and proposes URLs; a `for_each`
   of `web_fetch` tool steps (4 at a time) fetches them; a function keeps pages that returned
   HTTP 200 with at least 1,500 characters of text. Rejected pages (403s, bot-check pages) go back
   to the next round's search agent through `$previous`, so it can avoid those sites.
2. `claims` (for_each, 4 at a time): one agent per page extracts 3–6 claims, each with a quote.
   A function check rejects any quote not found on the page and sends the agent back to fix it.
   A page whose quotes still fail after 3 attempts is set to null (`on_error: null`).
3. `verified` (function): re-checks every quote and builds the numbered set of verified sources;
   pages without verified claims are dropped and listed. Fails if fewer than 2 remain.
4. `write` (until-loop, up to 4 rounds): a writer drafts the report from the verified claims only;
   an independent reviewer (separate conversation) approves it or lists failing sentences, and
   that feedback reaches the next draft via `$previous.review.feedback`. The run fails if the
   reviewer never approves.
5. `save` (tool step): writes `report.md` to the workspace.

## What the checks guarantee

- Every quote behind a cited source appears verbatim in that page's fetched text (whitespace,
  curly quotes and dash variants normalised; everything else exact, including case).
- The report cites only verified sources: every URL in it is in the verified set, every `[n]`
  refers to a verified source, and `## Sources` lists exactly the cited sources as
  `n. [Title](URL)` with the right URL for each number.
- Every sentence of the body carries a citation (code check).
- An independent reviewer judged that each cited sentence is supported by that source's quotes
  and that nothing goes beyond them. This last point is a model judgement, not a code check.

Not guaranteed: that the sources are correct, or that the reviewer caught every overstatement.

## Run

```bash
orchestrator run examples/verified-report/pipeline.yaml -i topic="How do mRNA vaccines work?"
```

`-i sources=5` (default) sets how many readable pages to collect.

## Example run

`example-run/` holds a real run with the default models (`report.md`, `outputs.json`,
`events.jsonl`): 92 s, 141,095 tokens (Haiku 117,468; Sonnet 23,627), about US$0.11. 4 of the
candidate pages were rejected (two 403s, two bot-check pages), so `gather` took a second round;
25 quotes from 5 sources were verified.

```
* gather: condition met after 2 iteration(s)
* claims: 5 item(s), up to 4 at a time
    claims[0]/extract: 1 check(s) failed (attempt 1/3): claim 5: this quote does not appear
    verbatim in the page text: "The mRNA fragments are translated in the cytoplasm ..."
    write#0/draft: 1 check(s) failed (attempt 1/3): this sentence has no [n] citation; cite it or
    remove it: 'MRNA is fragile, so it needs protection on its way into the body.'
* write: condition met after 1 iteration(s)
✓ done in 91.6s, 141,095 tokens
```

The reviewer approved the first draft in this run, so the revise loop did not need a second round.
