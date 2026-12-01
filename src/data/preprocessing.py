"""Deterministic preprocessing for TF-IDF; do not use for transformers."""

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import TypedDict

from src.data.validation import validate_label, validate_text

# Exclude trailing punctuation from URLs so sentiment punctuation is retained.
_URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>]+")
_MENTION = re.compile(r"(?<![\w@])@[A-Za-z0-9_]+")
_TRAILING_PUNCTUATION = ".,!?;:)]}"


def _replace_url(match: re.Match[str]) -> str:
    url = match.group(0)
    stripped = url.rstrip(_TRAILING_PUNCTUATION)
    return " URL " + url[len(stripped):]


def preprocess_text(text: object) -> str:
    """Normalize spaces and replace URLs/mentions, retaining case, emoji and negation.

    Use this same callable before vectorization at both training and inference.
    It does not learn vocabulary or tokenize transformer inputs.
    """
    value = validate_text(text)
    value = _URL.sub(_replace_url, value)
    value = _MENTION.sub(" USER ", value)
    return " ".join(value.split())


class PreparedRow(TypedDict):
    source_index: int
    text: str
    label: int


def prepare_training_rows(
    rows: Iterable[Mapping[str, object]], *, excluded_indices: Iterable[int] = ()
) -> list[PreparedRow]:
    """Prepare a derived training view; remove exact duplicates and conflicts.

    Identity is the original exact text, before normalization. All rows of a
    conflicting-text group are excluded, while identical same-label rows keep
    their first occurrence. Exclusions also remove exact copies of flagged rows.
    The caller's rows and evaluation splits are untouched.
    """
    validated: list[tuple[int, str, int]] = []
    labels_by_text: dict[str, set[int]] = defaultdict(set)
    for index, row in enumerate(rows):
        text = validate_text(row["text"])
        label = validate_label(row["label"])
        validated.append((index, text, label))
        labels_by_text[text].add(label)
    excluded = set(excluded_indices)
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= len(validated)
           for i in excluded):
        raise ValueError("excluded indices must refer to existing training rows")
    excluded_texts = {validated[i][1] for i in excluded}
    seen: set[str] = set()
    result: list[PreparedRow] = []
    for index, text, label in validated:
        if len(labels_by_text[text]) > 1 or text in seen or text in excluded_texts:
            continue
        seen.add(text)
        result.append({"source_index": index, "text": preprocess_text(text), "label": label})
    return result
