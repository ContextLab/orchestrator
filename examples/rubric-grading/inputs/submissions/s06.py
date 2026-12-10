import re


def parse_duration(text: str) -> int:
    """Return the duration in seconds, or 0 if the text is not a valid duration."""
    text = text.strip()
    match = re.fullmatch(r"(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s)?", text, re.IGNORECASE)
    if not text or match is None:
        return 0
    hours, minutes, seconds = (int(g) if g else 0 for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds
