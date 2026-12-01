"""Load and use a trusted, persisted scikit-learn pipeline."""
from collections.abc import Iterable
from pathlib import Path

import joblib

from src.data.validation import LABEL_NAMES


def load_model(path: str | Path):
    """Load a local trusted model; joblib files can execute code during loading."""
    return joblib.load(path)


def predict_labels(model, texts: Iterable[object]) -> list[str]:
    """Predict sentiment names for a nonempty batch of text strings."""
    values = model.predict(texts)
    return [LABEL_NAMES[int(value)] for value in values]
