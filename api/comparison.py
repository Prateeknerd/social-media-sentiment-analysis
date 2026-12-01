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


def load_comparison(settings: Settings) -> dict:
    try:
        test = _read_json(settings.report_dir / "final_test_results.json")
        benchmark = _read_json(settings.report_dir / "model_inference_benchmark.json")
        manifest = _read_json(settings.report_dir / "final_evaluation_manifest.json")
        if test["dataset_revision"] != manifest["dataset"]["revision"]:
            raise ValueError("Report dataset revisions differ")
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
                "test_metrics": {name: metrics[name] for name in ("accuracy", "macro_f1", "weighted_f1")},
                "artifact_size_bytes": benchmark[size_key], "validation_latency": measurements})
        return {"dataset": "TweetEval sentiment (original test split)", "dataset_revision": test["dataset_revision"],
            "test_rows": test["test_rows"], "test_disclosure": "Test text and labels were inspected in earlier EDA and duplicate auditing; labels were not used to select hyperparameters or checkpoints before final evaluation.",
            "latency_conditions": benchmark["conditions"], "models": result}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ComparisonUnavailable("Saved comparison reports are unavailable") from exc

