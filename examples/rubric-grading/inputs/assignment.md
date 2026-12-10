# Exercise: parse_duration

Write a function `parse_duration(text: str) -> int` that converts a duration such as `"1h30m"`,
`"45s"`, `"2h"` or `"1h 5m 10s"` into a total number of seconds.

Rules:

- The units are `h` (hours), `m` (minutes) and `s` (seconds). They may be upper or lower case.
- Each unit appears at most once, and units appear in the order h, m, s.
- Each unit is preceded directly by a non-negative whole number (one or more digits), e.g. `90m`.
  Values are not limited to 0-59: `90m` is 5400 seconds.
- Spaces between parts are allowed, and leading or trailing whitespace is ignored.
- Anything else must raise `ValueError`: empty or blank text, unknown units, a number without a
  unit, repeated or out-of-order units, negative numbers, decimal numbers.
