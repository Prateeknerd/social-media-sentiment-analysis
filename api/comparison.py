"""Read the previously recorded evaluation and benchmark results."""
import json
from pathlib import Path

from api.config import Settings


class ComparisonUnavailable(Exception):
    """The saved comparison data could not be read."""


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError("Report must be an object")
    return value


def _metrics(metrics: dict) -> dict:
    result = {name: metrics[name] for name in ("accuracy", "macro_f1", "weighted_f1")}
    if "per_class" in metrics:
        result["per_class"] = {label: {"precision": values["precision"], "recall": values["recall"],
            "f1": values["f1-score"], "support": int(values["support"])}
            for label, values in metrics["per_class"].items()}
        result["confusion_matrix"] = metrics["confusion_matrix"]
        result["label_order"] = metrics["label_order"]
    return result


def _validation_metrics(settings: Settings) -> dict:
    traditional_path = settings.report_dir / "traditional_validation_results.json"
    transformer_path = settings.report_dir / "transformer_validation_results.json"
    if not traditional_path.is_file() or not transformer_path.is_file():
        return {}
    traditional = _read_json(traditional_path)
    transformer = _read_json(transformer_path)
    selected = next(row for row in traditional["results"] if row["name"] == traditional["best_name"])
    best_epoch = next(row for row in transformer["epochs"] if row["epoch"] == transformer["best_epoch"])
    return {"logistic_regression": _metrics(selected["metrics"]), "distilbert": _metrics(best_epoch["metrics"])}


def load_comparison(settings: Settings) -> dict:
    try:
        test = _read_json(settings.report_dir / "final_test_results.json")
        benchmark = _read_json(settings.report_dir / "model_inference_benchmark.json")
        manifest = _read_json(settings.report_dir / "final_evaluation_manifest.json")
        if test["dataset_revision"] != manifest["dataset"]["revision"]:
            raise ValueError("Report dataset revisions differ")
        validation = _validation_metrics(settings)
        result = []
        for model_id, metric_key, size_key, prefix in (
            ("distilbert", "distilbert", "transformer_artifact_bytes", "transformer"),
            ("logistic_regression", "logistic_regression", "logistic_artifact_bytes", "logistic"),
        ):
            metrics = test["metrics"][metric_key]
            measurements = []
            for device in ("cpu", "cuda"):
                for batch_size in (1, 16):
                    key = f"{prefix}_{device}_batch_{batch_size}"
                    if key in benchmark["cases"]:
                        case = benchmark["cases"][key]
                        measurements.append({"device": device, "batch_size": batch_size,
                            "median_ms_per_post": case["median_ms_per_post"],
                            "posts_per_second": case["posts_per_second"]})
            result.append({"model": model_id,
                "test_metrics": _metrics(metrics), "validation_metrics": validation.get(model_id),
                "artifact_size_bytes": benchmark[size_key], "validation_latency": measurements})
        validation_classes = validation.get("distilbert", {}).get("per_class", {})
        validation_rows = sum(item["support"] for item in validation_classes.values()) if validation_classes else None
        return {"dataset": "TweetEval sentiment (original test split)", "dataset_revision": test["dataset_revision"],
            "test_rows": test["test_rows"], "validation_rows": validation_rows, "test_disclosure": "Test text and labels were inspected in earlier EDA and duplicate auditing; labels were not used to select hyperparameters or checkpoints before final evaluation.",
            "latency_conditions": benchmark["conditions"], "models": result}
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
        raise ComparisonUnavailable("Saved comparison reports are unavailable") from exc

