"""Paired bootstrap for the difference between two multiclass macro-F1 scores."""
import numpy as np


def _macro_f1_per_row(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute three-class macro-F1 independently for each row of integer labels."""
    scores = []
    for label in range(3):
        actual = y_true == label
        predicted = y_pred == label
        tp = (actual & predicted).sum(axis=1)
        denominator = actual.sum(axis=1) + predicted.sum(axis=1)
        scores.append(np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator != 0))
    return np.mean(scores, axis=0)


def paired_bootstrap_macro_f1(y_true, first, second, *, samples: int = 2000,
                              seed: int = 42, batch_size: int = 32) -> dict:
    """Resample the same rows for both models; report first minus second."""
    truth, a, b = (np.asarray(value) for value in (y_true, first, second))
    if truth.ndim != 1 or len(truth) == 0 or truth.shape != a.shape or truth.shape != b.shape:
        raise ValueError("truth and predictions must be equally sized nonempty one-dimensional arrays")
    if any(not np.isin(array, [0, 1, 2]).all() for array in (truth, a, b)):
        raise ValueError("all labels must be 0, 1, or 2")
    if samples < 1 or batch_size < 1:
        raise ValueError("samples and batch_size must be positive")
    rng = np.random.default_rng(seed)
    differences = []
    for start in range(0, samples, batch_size):
        count = min(batch_size, samples - start)
        indices = rng.integers(0, len(truth), size=(count, len(truth)))
        differences.extend((_macro_f1_per_row(truth[indices], a[indices]) -
                            _macro_f1_per_row(truth[indices], b[indices])).tolist())
    point = float(_macro_f1_per_row(truth[None, :], a[None, :])[0] -
                  _macro_f1_per_row(truth[None, :], b[None, :])[0])
    lower, upper = np.percentile(differences, [2.5, 97.5])
    return {"estimate": point, "lower_95": float(lower), "upper_95": float(upper),
            "samples": samples, "seed": seed, "method": "paired non-stratified row bootstrap, percentile 95% interval"}
