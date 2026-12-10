# rubric-grading

Grades eleven programming submissions against a rubric with two independent LLM graders. A third
model adjudicates only when the graders disagree. The pipeline then measures how well the final
grades agree with hidden reference tests that no grader sees.

**Inputs (synthetic).** `inputs/assignment.md` asks for `parse_duration("1h 30m") -> 5400` with
explicit rules. `inputs/submissions/s01-s11.py` were written by hand for this demo: three are
correct, and eight have the deliberate flaws listed in `inputs/FLAWS.md`. The hidden tests
(`inputs/hidden/reference_tests.py`, 13 valid and 12 invalid inputs) are never copied into the
workspace.

## Steps
1. `course` (function): copies the assignment, rubric and submissions into the workspace.
2. `grades` (for_each, `max_parallel: 4`), for each submission:
   - `code` (tool step `read_file`) and `tests` (custom tool step `run_hidden_tests`)
   - `graders` (**parallel**): `grader_a` (Sonnet) and `grader_b` (Haiku) score the rubric
     separately. Both see only the exercise, the rubric and the code.
   - `adjudicate` (agent, **`when:`** the totals differ by more than `threshold`, default 1):
     sees both grades and decides.
   - `final` (value step): the adjudicated grade, or else the mean of the two graders.
3. `agreement` (function): converts the test results into rubric points and compares them with
   the final grades. It writes `grades.md`.

## What the checks guarantee
- Every grade is typed. Expression checks keep each score in its rubric range and require
  `total` to equal the sum of the criteria. A grader that adds up wrong is sent back.
- The objective score comes from running the code, not from a model. Correctness is
  6 × (valid inputs passed / 13), and error handling is 2 × (invalid inputs rejected / 12).
- The agreement numbers are computed by code from the two sources: LLM grades and test results.

## Run
```bash
orchestrator run examples/rubric-grading/pipeline.yaml            # -i threshold=2 to adjudicate less
```

## From the recorded run (`example-run/grades.md`)
```
  > grades[4]/adjudicate [anthropic:claude-sonnet-5-5]
  > grades[10]/adjudicate [anthropic:claude-sonnet-5-5]
✓ done in 41.6s, 63,301 tokens
```
| submission | valid / invalid passed | test points (of 8) | A | B | adjudicated | final functional (of 8) |
|-|-|-|-|-|-|-|
| s06.py (returns 0 on bad input) | 13/13 / 0/12 | 6.0 | 8 | 7 | no | 6 |
| s07.py (an hour = 360 s) | 6/13 / 12/12 | 4.8 | 7 | 6 | no | 4.5 |

Over all eleven submissions: Pearson r = 0.79 for functional points, 0.90 for correctness and
0.85 for error handling. The mean absolute difference is 0.71 points out of 8, and 2 submissions
were adjudicated. Graders' traces are not reliable on their own. In this run, grader A's feedback
on s01 says `"1h 5m 10s"` gives 3725 seconds. The correct answer is 3910, which s01 returns.
