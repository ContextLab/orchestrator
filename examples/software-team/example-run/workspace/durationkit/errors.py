"""Exception type used for all invalid input in durationkit."""


class DurationError(ValueError):
    """Raised for invalid duration text, invalid field values, or ambiguous conversions."""
