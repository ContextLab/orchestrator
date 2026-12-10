# Code review: proven findings

4 suspected bugs; 4 confirmed by a failing test, 0 rejected.

## Confirmed

### `parse_duration`: Hours are converted at 360 seconds instead of 3600

The hours term is multiplied by 360 rather than 3600, so every duration with an hours component is undercounted by a factor of ten. The docstring's own example "1h30m" should be 5400 seconds, but the code returns 360 + 1800 = 2160.

Evidence: failed as predicted with AssertionError: assert 360 == 3600
 +  where 360 = parse_duration('1h')

```python
from target import parse_duration


def test_parse_duration_one_hour_is_3600_seconds():
    assert parse_duration("1h") == 3600
```

### `chunk`: Trailing shorter chunk is dropped

The range stop is len(items) - size + 1, so start indices stop before the final partial window. Any remainder shorter than size is silently omitted, contradicting the docstring's statement that the last chunk may be shorter. For example, with len 5 and size 2 the range is range(0, 4, 2), giving only starts 0 and 2, so [5] is lost. The same happens for any input whose length is not a multiple of size.

Evidence: failed as predicted with AssertionError: assert [[1, 2], [3, 4]] == [[1, 2], [3, 4], [5]]
  
  Right contains one more item: [5]
  Use -v to get more diff

```python
from target import chunk


def test_chunk_includes_trailing_shorter_chunk():
    assert chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
```

### `is_leap_year`: Century years divisible by 400 are reported as non-leap

The docstring says centuries are leap years when divisible by 400, but the code returns False for every year divisible by 100, including those divisible by 400 such as 2000. The condition is missing the `or year % 400 == 0` clause.

Evidence: failed as predicted with AssertionError: assert False is True
 +  where False = is_leap_year(2000)

```python
from target import is_leap_year


def test_is_leap_year_2000_is_leap():
    assert is_leap_year(2000) is True
```

### `merge_intervals`: Unsorted input is not sorted before merging

The docstring says the input may be in any order, but the function never sorts the intervals. It scans them in the given order and only compares each new interval's start with the end of the last merged interval. An interval that starts earlier than the current last interval is wrongly absorbed into it, which drops its start value and can lose intervals entirely.

Evidence: failed as predicted with AssertionError: assert [(5, 7)] == [(1, 4), (5, 7)]
  
  At index 0 diff: (5, 7) != (1, 4)
  Right contains one more item: (5, 7)
  Use -v to get more diff

```python
from target import merge_intervals


def test_merge_intervals_unsorted_input():
    assert merge_intervals([(5, 7), (1, 3), (2, 4)]) == [(1, 4), (5, 7)]
```

## Rejected

