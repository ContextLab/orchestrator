import re

FACTORS = {"h": 3600, "m": 60, "s": 1}


def parse_duration(text: str) -> int:
    text = text.strip().lower()
    if not text:
        raise ValueError("empty duration")
    parts = re.findall(r"(\d+)([hms])", text)
    if re.sub(r"\s+", "", text) != "".join(n + u for n, u in parts):
        raise ValueError(f"invalid duration: {text!r}")
    return sum(int(number) * FACTORS[unit] for number, unit in parts)
