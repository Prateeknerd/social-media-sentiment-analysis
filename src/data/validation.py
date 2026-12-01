"""Input validation shared by data preparation and future inference."""

from numbers import Integral

LABEL_NAMES = ("negative", "neutral", "positive")


def validate_text(text: object) -> str:
    """Return a nonblank string, or raise a clear error before preprocessing."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be empty or whitespace only")
    return text


def validate_label(label: object) -> int:
    """Validate TweetEval's integer labels; reject bools and coercion."""
    if isinstance(label, bool) or not isinstance(label, Integral):
        raise TypeError("label must be an integer: 0, 1, or 2")
    value = int(label)
    if value not in range(len(LABEL_NAMES)):
        raise ValueError("label must be 0 (negative), 1 (neutral), or 2 (positive)")
    return value
