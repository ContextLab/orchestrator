UNITS = {"h": 3600, "m": 60, "s": 1}
ORDER = "hms"


def parse_duration(text: str) -> int:
    text = text.strip().lower()
    if not text:
        raise ValueError("empty duration")
    total = 0
    last_unit = -1
    digits = ""
    for ch in text:
        if ch.isdigit():
            digits += ch
        elif ch in UNITS:
            if not digits:
                raise ValueError(f"unit {ch!r} without a number")
            position = ORDER.index(ch)
            if position <= last_unit:
                raise ValueError(f"unit {ch!r} repeated or out of order")
            total += int(digits) * UNITS[ch]
            last_unit = position
            digits = ""
        elif ch == " ":
            if digits:
                raise ValueError("number without a unit")
        else:
            raise ValueError(f"unexpected character {ch!r}")
    if digits:
        raise ValueError("number without a unit")
    return total
