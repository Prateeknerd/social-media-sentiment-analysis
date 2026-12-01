"""Pure data transformations and safe CSV handling for the dashboard."""
from io import BytesIO

import pandas as pd

MAX_BATCH = 32
MAX_TEXT = 5000
MAX_CSV_BYTES = 1_000_000
LABELS = ("negative", "neutral", "positive")


def validate_texts(texts: list[str]) -> list[str]:
    if not texts or len(texts) > MAX_BATCH:
        raise ValueError(f"Provide between 1 and {MAX_BATCH} texts.")
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Every text must be a nonblank string.")
        if len(text) > MAX_TEXT:
            raise ValueError(f"Each text must be at most {MAX_TEXT:,} characters.")
    return texts


def parse_csv(content: bytes) -> list[str]:
    if not content or len(content) > MAX_CSV_BYTES:
        raise ValueError("CSV must be nonempty and at most 1 MB.")
    try:
        frame = pd.read_csv(BytesIO(content), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("Provide a valid UTF-8 CSV with a text column.") from exc
    if "text" not in frame.columns:
        raise ValueError("CSV must contain a column named text.")
    return validate_texts(frame["text"].tolist())


def distribution(items) -> tuple[dict[str, int], dict[str, float]]:
    counts = dict.fromkeys(LABELS, 0)
    for item in items:
        label = item.sentiment
        if label not in counts or item.count < 0:
            raise ValueError("Invalid sentiment counts from the API.")
        counts[label] += item.count
    total = sum(counts.values())
    percentages = {key: (value / total * 100 if total else 0.0) for key, value in counts.items()}
    return counts, percentages


def batch_frame(texts: list[str], response) -> pd.DataFrame:
    if len(texts) != len(response.predictions):
        raise ValueError("The API returned an unexpected number of predictions.")
    rows = []
    for text, prediction in zip(texts, response.predictions, strict=True):
        rows.append({"text": text, "sentiment": prediction.sentiment, "class_index": prediction.class_index,
                     "model": prediction.model, **prediction.scores.model_dump()})
    return pd.DataFrame(rows)


def safe_csv(frame: pd.DataFrame) -> bytes:
    """Prefix spreadsheet formula-like strings in exports to prevent formula execution."""
    copy = frame.copy()
    for column in copy.columns:
        copy[column] = copy[column].map(lambda value: "'" + value if isinstance(value, str) and
            (value.startswith(("\t", "\r")) or value.lstrip().startswith(("=", "+", "-", "@"))) else value)
    return copy.to_csv(index=False).encode("utf-8-sig")
