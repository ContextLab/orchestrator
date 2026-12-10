# Rubric (10 points)

- **correctness (0-6)**: valid durations are converted correctly in every case the rules allow
  (all three units, any subset of them, upper or lower case, spaces between parts, large values).
  Deduct for every rule a valid input could break.
- **error_handling (0-2)**: every kind of invalid input listed in the exercise raises `ValueError`
  (not another exception, not a default value).
- **quality (0-2)**: readable, idiomatic Python; no needless repetition or dead code.
