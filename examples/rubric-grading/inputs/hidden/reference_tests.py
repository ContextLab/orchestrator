"""Hidden reference tests for parse_duration. The graders never see this file.

Usage: python3 reference_tests.py path/to/submission.py
Prints one JSON object: {"passed", "total", "valid_passed", "valid_total", "invalid_passed",
"invalid_total", "failures"}.
"""

import importlib.util
import json
import sys

VALID = [
    ("1h30m", 5400), ("45s", 45), ("2h", 7200), ("1h 5m 10s", 3910), ("10m", 600), ("0s", 0),
    ("1H30M", 5400), ("2h 15S", 7215), ("  3m  ", 180), ("90m", 5400), ("1h5s", 3605),
    ("100h", 360000), ("007s", 7),
]
INVALID = ["", "   ", "5", "1d", "1h1h", "30m1h", "-5m", "1.5h", "h", "1h 30", "abc", "1m2m"]


def main(path: str) -> None:
    spec = importlib.util.spec_from_file_location("submission", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        parse = module.parse_duration
    except Exception as exc:  # the submission does not even load
        print(json.dumps({"passed": 0, "total": len(VALID) + len(INVALID), "valid_passed": 0,
                          "valid_total": len(VALID), "invalid_passed": 0,
                          "invalid_total": len(INVALID), "failures": [f"import: {exc!r}"]}))
        return
    failures = []
    for text, expected in VALID:
        try:
            got = parse(text)
        except Exception as exc:
            failures.append(f"parse_duration({text!r}) raised {type(exc).__name__}; expected {expected}")
            continue
        if got != expected:
            failures.append(f"parse_duration({text!r}) returned {got!r}; expected {expected}")
    valid_failed = len(failures)
    for text in INVALID:
        try:
            got = parse(text)
        except ValueError:
            continue
        except Exception as exc:
            failures.append(f"parse_duration({text!r}) raised {type(exc).__name__}; expected ValueError")
            continue
        failures.append(f"parse_duration({text!r}) returned {got!r}; expected ValueError")
    total = len(VALID) + len(INVALID)
    print(json.dumps({"passed": total - len(failures), "total": total,
                      "valid_passed": len(VALID) - valid_failed, "valid_total": len(VALID),
                      "invalid_passed": len(INVALID) - (len(failures) - valid_failed),
                      "invalid_total": len(INVALID), "failures": failures}))


if __name__ == "__main__":
    main(sys.argv[1])
