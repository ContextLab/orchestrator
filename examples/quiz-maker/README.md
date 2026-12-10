# quiz-maker

Turns a text into a reading quiz and keeps only the questions that survive two independent tests:
the answer key is backed by a quote found verbatim in the text, and a separate solver, which never
sees the key, reaches the same answer from the text alone. Questions that are ambiguous, mis-keyed
or answerable only from outside knowledge tend to fail the second test and are dropped (and listed).

The sample input is Lecture I of Michael Faraday's *The Chemical History of a Candle* (public
domain, from Project Gutenberg; see `inputs/SOURCE.md` for the source and the small edits made).

## Steps

1. `write` (parallel block): one agent writes multiple-choice questions, another short-answer
   questions, at the same time. Each answer key comes with an evidence quote.
2. `questions` (function): numbers the questions Q1, Q2, ...
3. `solved` (for_each, 4 at a time), per question:
   - `solve`: runs the sub-pipeline `solve.yaml`, which receives only the text, the question and
     the options. A fast model answers and must back its answer with a verbatim quote.
   - `judge` (only `when` the question is short-answer): an agent decides whether the solver's
     answer means the same as the key. Multiple-choice answers are compared by exact letter.
4. `quiz` (function): keeps the questions answered correctly, renders `quiz.md` (questions, then
   answer key with evidence), and lists the dropped ones with the solver's answer.
5. `save` (tool step): writes `quiz.md` to the workspace.

## What the checks guarantee

- Every kept question's evidence quote appears verbatim in the text (code check, after collapsing
  whitespace and unifying curly quotes and dashes). The solver's supporting quote is checked the
  same way.
- Every multiple-choice question has exactly 4 distinct options; the counts match the request.
- The solver cannot have seen the key: `solve.yaml` has no input that carries it.
- A multiple-choice question is kept only if the solver picked the keyed letter (exact match).
  For short answers the match is an LLM judgement (`judge`), not a code check; its reason is
  recorded for every dropped question.

What it does not guarantee: that the questions are good teaching questions, or that a question the
solver got right is unambiguous for a human.

## Run

```bash
orchestrator run examples/quiz-maker/pipeline.yaml \
  -i text=@examples/quiz-maker/inputs/candle-lecture-1.txt
```

Options: `-i multiple_choice=6 -i short_answer=4` (the defaults).

## Example run

`example-run/` holds a real run with the default models (`quiz.md`, `outputs.json`,
`events.jsonl`): 18 s, 150,190 tokens (Sonnet 33,808; Haiku 116,382), about US$0.10.

```
  > write/mc [anthropic:claude-sonnet-5-5]
  > write/short [anthropic:claude-sonnet-5-5]
    write/short: 1 check(s) failed (attempt 1/3): write exactly the requested number of questions
* solved: 10 item(s), up to 4 at a time
    solved[0]/solve/answer: 1 check(s) failed (attempt 1/3): answer: the quote 'the ascending
    current of air playing upon all sides, which keeps the exterior of the candle cool' does not
    appear verbatim in the text. ...
  > solved[6]/judge [anthropic:claude-haiku-5-5]
✓ done in 18.2s, 150,190 tokens
# outputs (condensed): {"quiz_file": "quiz.md", "generated": 10, "kept": 10, "dropped": []}
```

In this run the solver agreed with all 10 keys, so nothing was dropped; the filter did not get to
show its effect on this text. Both check failures above were fixed by the agents on their second
attempt.
