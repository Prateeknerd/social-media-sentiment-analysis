"""Evaluation helpers with explicit and stable sentiment ordering."""
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.data.validation import LABEL_NAMES


def evaluate_predictions(y_true, y_pred) -> dict:
    """Return JSON-serializable metrics; confusion rows are truth, columns predictions."""
    classes = [0, 1, 2]
    report = classification_report(
        y_true, y_pred, labels=classes, target_names=LABEL_NAMES,
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)),
        "per_class": {name: report[name] for name in LABEL_NAMES},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "label_order": list(LABEL_NAMES),
    }
