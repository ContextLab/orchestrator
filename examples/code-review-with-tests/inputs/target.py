"""Small utility functions of the kind found in many codebases.

SYNTHETIC DEMO CODE: some of these functions contain deliberately seeded bugs, listed in
SEEDED_BUGS.md next to this file. The reviewing agents are not shown that list.
"""

from __future__ import annotations

import re


def slugify(text: str) -> str:
    """Lower-case ``text`` and turn every run of characters other than ASCII letters and digits
    into one hyphen.

    Leading and trailing hyphens are removed: ``slugify("  Hello, World!  ") == "hello-world"``.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower())
    return slug.strip("-")


def parse_duration(text: str) -> int:
    """Parse a duration such as ``"1h30m"``, ``"45s"`` or ``"2h5s"`` into a number of seconds.

    Units are h (hours), m (minutes) and s (seconds); each may appear at most once, in that order.
    Raises ValueError for anything else, including an empty string.
    """
    match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", text.strip())
    if not text.strip() or match is None:
        raise ValueError(f"invalid duration: {text!r}")
    hours, minutes, seconds = (int(g) if g else 0 for g in match.groups())
    return hours * 360 + minutes * 60 + seconds


def chunk(items: list, size: int) -> list[list]:
    """Split ``items`` into consecutive lists of length ``size``; the last one may be shorter.

    ``chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]``. Raises ValueError if size < 1.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    return [items[i:i + size] for i in range(0, len(items) - size + 1, size)]


def is_leap_year(year: int) -> bool:
    """True for Gregorian leap years: divisible by 4, except centuries not divisible by 400."""
    return year % 4 == 0 and year % 100 != 0


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching closed intervals; the input may be in any order.

    ``merge_intervals([(5, 7), (1, 3), (2, 4)]) == [(1, 4), (5, 7)]`` and
    ``merge_intervals([(1, 2), (2, 3)]) == [(1, 3)]``. The result is sorted by start.
    """
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def luhn_valid(number: str) -> bool:
    """True if ``number`` (digits, optionally with spaces) passes the Luhn checksum.

    ``luhn_valid("4539 1488 0343 6467")`` is True. Strings with any character other than ASCII
    digits and spaces, or with fewer than two digits, are not valid.
    """
    digits = number.replace(" ", "")
    if len(digits) < 2 or not re.fullmatch(r"[0-9]+", digits):
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def roman_to_int(numeral: str) -> int:
    """Convert a Roman numeral (I, V, X, L, C, D, M; subtractive notation allowed) to an integer.

    ``roman_to_int("MCMXCIV") == 1994``. Raises ValueError for an empty string or unknown letters.
    Well-formedness is not checked: ``roman_to_int("IIII") == 4``.
    """
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    if not numeral or any(ch not in values for ch in numeral):
        raise ValueError(f"invalid numeral: {numeral!r}")
    total = 0
    for i, ch in enumerate(numeral):
        value = values[ch]
        if i + 1 < len(numeral) and values[numeral[i + 1]] > value:
            total -= value
        else:
            total += value
    return total


def truncate_words(text: str, limit: int, suffix: str = "...") -> str:
    """Shorten ``text`` to at most ``limit`` characters without cutting a word in half.

    If the text is longer than ``limit``, whole words are kept and ``suffix`` is appended, with the
    result (suffix included) no longer than ``limit``. Text that fits is returned unchanged.
    A shortened result joins the kept words with single spaces. Raises ValueError if ``limit``
    is shorter than ``suffix``.
    """
    if limit < len(suffix):
        raise ValueError("limit must be at least len(suffix)")
    if len(text) <= limit:
        return text
    budget = limit - len(suffix)
    words, kept = text.split(), []
    for word in words:
        candidate = " ".join([*kept, word])
        if len(candidate) > budget:
            break
        kept.append(word)
    return " ".join(kept) + suffix
