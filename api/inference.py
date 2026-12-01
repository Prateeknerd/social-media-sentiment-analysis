"""Model-specific batch prediction using the existing inference utilities."""
from typing import Any

import numpy as np

from src.data.validation import LABEL_NAMES


def predict_batch(model_id: str, model: Any, texts: list[str]) -> list[dict]:
    """Return ordered labels and uncalibrated class scores in a common format."""
    if model_id == "logistic_regression":
        classes = model.named_steps["classifier"].classes_.tolist()
        if classes != list(range(len(LABEL_NAMES))):
            raise ValueError("Unexpected logistic model label ordering")
        values = np.asarray(model.predict_proba(texts))
        if values.shape != (len(texts), len(LABEL_NAMES)) or not np.isfinite(values).all():
            raise ValueError("Unexpected logistic model score shape or values")
        raw = [{"label": LABEL_NAMES[int(row.argmax())],
                "scores": dict(zip(LABEL_NAMES, row.tolist(), strict=True))} for row in values]
    elif model_id == "distilbert":
        raw = model.predict_batch(texts, batch_size=8)
    else:
        raise ValueError("Unknown model")
    if len(raw) != len(texts):
        raise ValueError("Prediction count mismatch")
    results = []
    for item in raw:
        label, scores = item["label"], item["scores"]
        if label not in LABEL_NAMES or set(scores) != set(LABEL_NAMES):
            raise ValueError("Unexpected sentiment labels")
        if any(not np.isfinite(value) or value < 0 or value > 1 for value in scores.values()):
            raise ValueError("Invalid model score")
        results.append({"sentiment": label, "class_index": LABEL_NAMES.index(label),
                        "model": model_id, "scores": scores})
    return results
