# Seeded bugs (ground truth)

`target.py` is synthetic code written for this demo. Four of its eight functions contain a bug
planted on purpose; the other four are believed correct. `reference_fixed.py` is the same file with
exactly these four bugs corrected. Neither this file nor the reference is shown to the agents;
`helpers.py` reads the table below and runs tests against the reference only when scoring.

| id | function | bug | correct behaviour |
|-|-|-|-|
| S1 | parse_duration | hours multiplied by 360 | hours * 3600 |
| S2 | chunk | `range(0, len(items) - size + 1, size)` drops a final partial chunk | `range(0, len(items), size)` |
| S3 | is_leap_year | century rule ignores divisibility by 400 (2000 is reported as not leap) | `year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)` |
| S4 | merge_intervals | input is not sorted first, so unsorted input is merged wrongly | iterate over `sorted(intervals)` |

Believed correct (decoys): slugify, luhn_valid, roman_to_int, truncate_words.
