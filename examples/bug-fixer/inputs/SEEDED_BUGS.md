# Seeded bugs (ground truth)

`repo/` is a synthetic library written for this demo. Four bugs were planted in
`repo/statkit/core.py` on purpose. The pipeline never shows this file to the agents; `helpers.py`
reads the table below to score the run. Each row: id | file | function | bug | correct behaviour.

| id | file | function | bug | correct behaviour |
|-|-|-|-|-|
| B1 | statkit/core.py | median | even-length input returns the upper middle value | mean of the two middle values |
| B2 | statkit/core.py | variance | `sample` flag inverted: divides by n for samples and n - 1 for populations | n - 1 when `sample=True`, n otherwise |
| B3 | statkit/core.py | percentile | rank computed as `p / 100 * n` | rank `p / 100 * (n - 1)` (numpy 'linear') |
| B4 | statkit/core.py | moving_average | loop stops one window early (`range(window, len - 1)`) | `range(window, len(values))` |

Visible tests that fail because of them (8 of 17): test_median_even, test_describe (B1);
test_variance_sample, test_variance_population, test_stdev_population (B2);
test_percentile_interpolates, test_iqr (B3); test_moving_average (B4).

`hidden_tests/test_hidden.py` (10 tests) is never shown to the agents. All of its tests pass once
the four bugs are fixed as described above, and they use different data from the visible tests.
