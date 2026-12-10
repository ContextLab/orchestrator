# The submissions (synthetic)

All eleven submissions were written by hand for this demo; none comes from a real student. Each
flaw was put in deliberately. Hidden-test results are from `hidden/reference_tests.py` (25 cases:
13 valid inputs, 12 invalid ones).

| file | deliberate flaw | hidden tests |
|-|-|-|
| s01.py | none (regex with `fullmatch`) | 25/25 |
| s02.py | none (character loop that tracks unit order) | 25/25 |
| s03.py | none in behaviour; very repetitive, unidiomatic style (`== True`, long `or` chain, magic numbers) | 25/25 |
| s04.py | case-sensitive: forgets `re.IGNORECASE`, so `1H30M` is rejected | 23/25 |
| s05.py | never checks unit order or repetition: `1h1h` and `30m1h` are accepted | 22/25 |
| s06.py | returns 0 for invalid input instead of raising `ValueError` | 13/25 |
| s07.py | wrong constant: an hour is 360 seconds | 18/25 |
| s08.py | no spaces allowed between parts: `1h 5m 10s` is rejected | 23/25 |
| s09.py | `re.search` instead of `fullmatch`: trailing garbage and repeated units are ignored | 21/25 |
| s10.py | parses numbers with `float`, so `-5m` and `1.5h` are accepted; no order check | 20/25 |
| s11.py | unknown units raise `KeyError`; stray characters such as `-` and `.` are skipped | 21/25 |
