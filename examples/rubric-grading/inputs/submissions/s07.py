import re

SECONDS_PER = {"h": 360, "m": 60, "s": 1}


def parse_duration(text: str) -> int:
    text = text.strip().lower()
    match = re.fullmatch(r"(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s)?", text)
    if not text or match is None:
        raise ValueError(f"invalid duration: {text!r}")
    values = dict(zip("hms", match.groups()))
    return sum(int(v) * SECONDS_PER[u] for u, v in values.items() if v)
