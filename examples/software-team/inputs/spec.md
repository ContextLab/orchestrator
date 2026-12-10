# durationkit: ISO 8601 durations for Python

A small, dependency-free Python 3.11+ package named `durationkit` for parsing, formatting,
normalizing and adding ISO 8601 durations such as `P3Y6M4DT12H30M5S`, with a command-line tool.

## Public API (importable from `durationkit`)

### `DurationError`
Subclass of `ValueError`. Raised for every invalid input described below.

### `Duration`
An immutable (frozen) dataclass with integer fields `years`, `months`, `weeks`, `days`, `hours`,
`minutes` and a `float` field `seconds`, all defaulting to 0. Constructing one with a negative
value raises `DurationError`. Two durations are equal when all seven fields are equal
(`Duration(hours=1) != Duration(minutes=60)`).

- `d.total_seconds() -> float`: weeks count as 7 days, days as 86400 s, hours as 3600 s, minutes
  as 60 s. Raises `DurationError` if `years` or `months` is non-zero (their length is ambiguous).
- `d + other` (both `Duration`): field-by-field sum, returning a new `Duration`. Adding anything
  else returns `NotImplemented` (so Python raises `TypeError`).
- `str(d)` is the same as `format_duration(d)`.

### `parse_duration(text: str) -> Duration`
Accepts `P[nY][nM][nW][nD][T[nH][nM][nS]]`:
- `P` is required and upper-case; the designators `Y M W D T H M S` are upper-case.
- At least one component must be present (`P` and `PT` alone are invalid).
- If `T` is present it must be followed by at least one of H, M, S.
- Components appear in the order shown, each at most once. `M` before `T` is months, after `T`
  minutes.
- Numbers are non-negative integers, except seconds, which may have a fractional part with `.` or
  `,` as the separator (`PT1.5S`, `PT1,5S`). A fraction on any other component is invalid.
- No signs, spaces, or other characters are allowed; leading/trailing whitespace is invalid.
- Anything else raises `DurationError` whose message contains the offending text.

### `format_duration(d: Duration) -> str`
The canonical form: components in the order above, zero components omitted, `T` only when a time
component is present, and `PT0S` for an all-zero duration. Seconds are written without a trailing
`.0` and without trailing zeros (`PT1.5S`, `PT2S`) and always use `.`.
`parse_duration(format_duration(d)) == d` for every valid `d`.

### `normalize(d: Duration) -> Duration`
Carries overflow upward: whole minutes of `seconds >= 60` into minutes, minutes >= 60 into hours,
hours >= 24 into days. It never converts days into weeks or months, or months into years, and
keeps fractional seconds. Example: `PT90M` → `PT1H30M`; `PT36H` → `P1DT12H`; `PT3725.5S` →
`PT1H2M5.5S`.

## Command line: `python -m durationkit <command> <duration>`

| command | prints |
|-|-|
| `seconds` | `total_seconds()`, formatted like `5400` for whole numbers and `1.5` otherwise |
| `normalize` | `format_duration(normalize(d))` |
| `format` | `format_duration(parse_duration(text))` (canonical form) |

Output goes to stdout followed by a newline, with exit code 0. An invalid duration, an unknown
command, or `seconds` on a duration with years or months prints a one-line message starting with
`error:` to stderr and exits with code 2.

Examples: `python -m durationkit seconds PT1H30M` prints `5400`;
`python -m durationkit normalize PT90M` prints `PT1H30M`;
`python -m durationkit format P0Y1DT0H` prints `P1D`.
