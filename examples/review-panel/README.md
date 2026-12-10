# review-panel

A panel of reviewers critiques a document in parallel, each through a different lens (by default
clarity, argument, evidence and audience). An editor merges their critiques into a prioritised
revision plan. Every critique must quote the document exactly, so each point can be traced back to
the text. To measure the panel, the sample input is an op-ed draft with 11 known problems planted
in it, and the pipeline reports how many of them the panel caught.

`inputs/essay.md` is synthetic: a plausible but flawed ~1,000-word op-ed about a fictional town.
`inputs/SEEDED_ISSUES.md` lists the planted problems. That list is the ground truth, and it comes
from how the essay was written, not from a model.

## Steps

1. `reviews` (for_each over `lenses`, 4 at a time): one reviewer agent per lens returns 3–8 typed
   critiques (`quote`, `problem`, `suggestion`, `severity`). A function check rejects any quote
   that is not in the document.
2. `critiques` (function): numbers the critiques C1, C2, ... and tags each with its lens.
3. `editor`: merges them into 4–8 priorities, each citing critique ids. A function check confirms
   that the ids exist and that every major critique is cited. An independent review check confirms
   that each priority reflects its critiques faithfully and that the ordering is sensible.
4. `render` (function) and `save` (tool step): write `report.md`, showing each priority with the
   reviewers' exact quotes.
5. `recall` (sub-pipeline `recall.yaml`, runs only `when` `seeded_issues` is given): code parses
   the seeded list; an LLM matcher decides which critiques identify each seeded issue; a reviewer
   audits those matches; code counts the result.

## What the checks guarantee

- Every critique's quote appears verbatim in the document (code check; whitespace, curly quotes
  and dashes normalised).
- The report cites only real critiques, and no major critique is dropped (code check).
- The report is faithful to the critiques and sensibly ordered (independent reviewer; a model
  judgement).
- Recall method: whether a critique "catches" a seeded issue is decided by an LLM matcher, and a
  second LLM audits each match. The count and the list of missed issues are computed by code. The
  matching is therefore a model judgement, but every match and its one-line reason is in
  `outputs.json` (`seeded_matches`), so a reader can check them. The reviewers never see the
  seeded list.

## Run

```bash
orchestrator run examples/review-panel/pipeline.yaml \
  -i document=@examples/review-panel/inputs/essay.md \
  -i seeded_issues=@examples/review-panel/inputs/SEEDED_ISSUES.md
```

Leave out `seeded_issues` to review your own document. Pass your own lenses with `-i 'lenses=[...]'`.

## Example run

`example-run/` holds a real run with the default models (`report.md`, `outputs.json`,
`events.jsonl`): 79 s, 91,261 tokens (all Sonnet), about US$0.31. There were 31 critiques
(7/8/8/8 per lens) and 8 priorities. The panel caught 11 of 11 seeded issues. The audit rejected
the matcher's first answer as too generous before approving the second.

```
* reviews: 4 item(s), up to 4 at a time
✓ editor (30.2s)
* recall: running pipeline 'seeded-recall'
    recall/match: 1 check(s) failed (attempt 1/3): reviewer: Wrong matches. (1) S9: C15 and C21 do
    not identify the audience-mismatch flaw. Both call the paragraph 'jargon-heavy' only in passing...
    ✓ recall/match (33.5s)
✓ done in 79.1s, 91,261 tokens
# outputs.json (condensed): "recall": {"caught": 11, "total": 11, "recall": 1.0, "missed": []}
```
