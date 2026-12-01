"""Serializable preprocessing and tokenization for the traditional classifier."""
import re
from collections.abc import Iterable

from src.data.preprocessing import preprocess_text

_TOKEN_PATTERN = re.compile(r"(?u)#?\w+(?:['’]\w+)*|[^\w\s]")


def normalize_batch(texts: Iterable[object]) -> list[str]:
    """Validate and preprocess a nonempty batch consistently for fit and predict."""
    if isinstance(texts, (str, bytes)):
        raise TypeError("texts must be an iterable of strings, not a single string")
    try:
        processed = [preprocess_text(text) for text in texts]
    except TypeError as exc:
        raise TypeError("texts must be an iterable of valid strings") from exc
    if not processed:
        raise ValueError("texts must contain at least one item")
    return processed


def sentiment_tokenize(text: str) -> list[str]:
    """Keep hashtags, contractions, single-character words, symbols and emoji."""
    return _TOKEN_PATTERN.findall(text)
