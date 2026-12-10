"""Check functions for the grounded-summary tutorial."""

import re


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def quotes_are_verbatim(output: dict, text: str) -> list[str]:
    """Every quote must appear in the text (ignoring case and whitespace)."""
    source = _normalize(text)
    return [f"point {i + 1}: this quote is not in the text: {p['quote']!r}"
            for i, p in enumerate(output["points"]) if _normalize(p["quote"]) not in source]
