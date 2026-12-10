def parse_duration(text: str) -> int:
    text = text.strip().lower().replace(" ", "")
    if not text:
        raise ValueError("empty duration")
    total = 0
    number = ""
    for ch in text:
        if ch.isdigit() or ch in ".-":
            number += ch
        elif ch in "hms":
            value = int(float(number))
            total += value * {"h": 3600, "m": 60, "s": 1}[ch]
            number = ""
        else:
            raise ValueError(f"unknown unit {ch!r}")
    if number:
        raise ValueError("number without a unit")
    return total
