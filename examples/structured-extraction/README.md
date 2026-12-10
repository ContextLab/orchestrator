# structured-extraction

Pulls typed bibliographic records out of 20 raw arXiv abstract pages in parallel, then scores
every record against metadata that the model never sees.

**Data.** `fetch_data.py` took the first two papers submitted in the first week of March 2025 in
each of ten arXiv categories. It saved the scraped text of each abstract page (navigation and all)
to `inputs/papers/`, and the arXiv API's Atom metadata (title, authors, year, primary category) to
`inputs/ground_truth.json`. The page text and the API are separate sources. Several papers are
cross-listed, so their primary category differs from the category they were found under.

## Steps
1. `documents` (function): copies the page texts into the workspace. The ground truth stays out.
2. `records` (for_each, `max_parallel: 8`), for each page:
   - `page` (tool step `read_file`)
   - `record` (agent, `fast` model): returns `{title, authors, year, primary_category,
     contribution}`. The answer is typed and checked.
3. `scores` (function): compares each record with the API metadata and writes `accuracy.md`
   and `records.json`.

## What the checks guarantee
- Type: every record has all five fields with the right types (`year` is an integer, `authors`
  is a list).
- `grounded_in_page` (function check): the title, every author, the year and `(category)` all
  occur in that page's text. A record cannot contain an invented name or title. When the check
  fails, the agent is told which value was missing and revises its answer.
- An expression check limits the contribution to one sentence of at most 40 words.
- Scoring is done by code against the arXiv API. The contribution sentence has no ground truth,
  so it is not scored.

## Run
```bash
export ANTHROPIC_API_KEY=...
orchestrator run examples/structured-extraction/pipeline.yaml
.venv/bin/python examples/structured-extraction/fetch_data.py   # optional: re-download the inputs
```

## From the recorded run (`example-run/`)
```
* records: 20 item(s), up to 8 at a time
  > records[0]/record [anthropic:claude-haiku-5-5]
  ...
✓ done in 7.5s, 62,480 tokens
```
| field | accuracy |
|-|-|
| title | 1.000 |
| authors_exact | 1.000 |
| year | 1.000 |
| primary_category | 1.000 |

The task is not trivial. In an earlier debugging run, one title was copied from the page with
LaTeX (`H$\beta$`) where the API has `H$β$`. The scorer counted that as a miss, and the grounding
check accepted it, since that form does occur on the page.
