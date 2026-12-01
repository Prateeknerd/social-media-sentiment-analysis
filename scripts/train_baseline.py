"""Train and select a traditional sentiment classifier on validation only.

Run from the project root with BLAS thread counts configured before Python starts.
The held-out test split is never loaded by this script.
"""
import json
import os
import platform
import tempfile
import time
import warnings
from pathlib import Path

import joblib
import mlflow
import numpy as np
import sklearn
from datasets import load_from_disk
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.data.preprocessing import preprocess_text
from src.data.validation import LABEL_NAMES
from src.models.evaluate import evaluate_predictions
from src.models.features import normalize_batch, sentiment_tokenize

ROOT = Path(__file__).resolve().parents[1]
REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"
SEED = 42
CONFIGURATIONS = [
    {"name": "unigram", "ngram_range": (1, 1), "max_features": 50000, "min_df": 2, "C": 1.0, "class_weight": None},
    {"name": "bigram", "ngram_range": (1, 2), "max_features": 100000, "min_df": 2, "C": 1.0, "class_weight": None},
    {"name": "bigram_balanced", "ngram_range": (1, 2), "max_features": 100000, "min_df": 2, "C": 1.0, "class_weight": "balanced"},
    {"name": "bigram_low_c", "ngram_range": (1, 2), "max_features": 100000, "min_df": 2, "C": 0.25, "class_weight": None},
    {"name": "bigram_compact", "ngram_range": (1, 2), "max_features": 60000, "min_df": 3, "C": 2.0, "class_weight": None},
]


def make_pipeline(config: dict) -> Pipeline:
    return Pipeline([
        ("preprocess", FunctionTransformer(normalize_batch, validate=False)),
        ("tfidf", TfidfVectorizer(tokenizer=sentiment_tokenize, token_pattern=None,
            lowercase=True, ngram_range=tuple(config["ngram_range"]),
            max_features=config["max_features"], min_df=config["min_df"], dtype=np.float64)),
        ("classifier", LogisticRegression(C=config["C"], class_weight=config["class_weight"],
            solver="lbfgs", max_iter=500, random_state=SEED)),
    ])


def log_metrics(metrics: dict) -> None:
    mlflow.log_metrics({f"validation_{key}": metrics[key] for key in ("accuracy", "macro_f1", "weighted_f1")})
    for name, values in metrics["per_class"].items():
        mlflow.log_metrics({f"validation_{name}_{key}": float(values[key]) for key in ("precision", "recall", "f1-score")})


def log_artifacts(model, metrics: dict) -> None:
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        joblib.dump(model, directory / "model.joblib", compress=3)
        (directory / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        mlflow.log_artifacts(str(directory))


def main() -> None:
    raw_root = ROOT / "data" / "raw" / f"tweet_eval_sentiment_{REVISION}"
    derived_root = ROOT / "data" / "processed" / f"tweet_eval_tfidf_{REVISION}"
    # Load split directories individually: never load the test split for training.
    raw_train = load_from_disk(str(raw_root / "train"))
    raw_validation = load_from_disk(str(raw_root / "validation"))
    derived_train = load_from_disk(str(derived_root / "train"))
    indices = derived_train["source_index"]
    if len(set(indices)) != len(indices):
        raise ValueError("Derived training source indices must be unique")
    x_train = [raw_train[int(index)]["text"] for index in indices]
    y_train = [raw_train[int(index)]["label"] for index in indices]
    if any(preprocess_text(text) != row["text"] or label != row["label"]
           for text, label, row in zip(x_train, y_train, derived_train, strict=True)):
        raise ValueError("Derived rows do not match the pinned raw training data")
    x_val = raw_validation["text"]
    y_val = raw_validation["label"]
    print(f"Training rows: {len(x_train)}; validation rows: {len(x_val)}", flush=True)
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    client = mlflow.tracking.MlflowClient()
    name = "traditional_sentiment_validation"
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = client.create_experiment(name, artifact_location=(ROOT / "mlartifacts").as_uri())
    else:
        experiment_id = experiment.experiment_id
    common = {"dataset_revision": REVISION, "train_rows": len(x_train), "validation_rows": len(x_val),
              "seed": SEED, "python": platform.python_version(), "scikit_learn": sklearn.__version__}
    results = []
    with mlflow.start_run(experiment_id=experiment_id, run_name="majority_baseline") as run:
        mlflow.log_params({**common, "model": "DummyClassifier", "strategy": "most_frequent"})
        baseline = DummyClassifier(strategy="most_frequent")
        start = time.perf_counter()
        baseline.fit(x_train, y_train)
        elapsed = time.perf_counter() - start
        metrics = evaluate_predictions(y_val, baseline.predict(x_val))
        mlflow.log_metric("training_seconds", elapsed)
        log_metrics(metrics)
        log_artifacts(baseline, metrics)
        results.append({"name": "majority_baseline", "config": {"strategy": "most_frequent"},
                        "training_seconds": elapsed, "metrics": metrics, "run_id": run.info.run_id})
        print(f"Baseline macro F1: {metrics['macro_f1']:.4f}", flush=True)
    best_score = -1.0
    best_model = None
    best_record = None
    for config in CONFIGURATIONS:
        with mlflow.start_run(experiment_id=experiment_id, run_name=config["name"]) as run:
            mlflow.log_params({**common, **config, "model": "tfidf_logistic_regression", "max_iter": 500, "solver": "lbfgs"})
            pipeline = make_pipeline(config)
            start = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                pipeline.fit(x_train, y_train)
            elapsed = time.perf_counter() - start
            metrics = evaluate_predictions(y_val, pipeline.predict(x_val))
            mlflow.log_metric("training_seconds", elapsed)
            mlflow.log_metric("vocabulary_size", len(pipeline.named_steps['tfidf'].vocabulary_))
            log_metrics(metrics)
            log_artifacts(pipeline, metrics)
            record = {"name": config["name"], "config": config, "training_seconds": elapsed,
                      "metrics": metrics, "run_id": run.info.run_id,
                      "vocabulary_size": len(pipeline.named_steps['tfidf'].vocabulary_)}
            results.append(record)
            if metrics["macro_f1"] > best_score:
                best_score, best_model, best_record = metrics["macro_f1"], pipeline, record
            print(f"{config['name']}: macro F1 {metrics['macro_f1']:.4f}; fit {elapsed:.2f}s", flush=True)
    if best_model is None:
        raise RuntimeError("No model was selected")
    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "tfidf_logistic_regression.joblib"
    joblib.dump(best_model, model_path, compress=3)
    model_metadata = {"dataset_revision": REVISION, "label_mapping": dict(enumerate(LABEL_NAMES)),
        "selection_metric": "validation macro_f1", "best_run_id": best_record["run_id"],
        "best_configuration": best_record["config"], "versions": {"python": platform.python_version(),
        "scikit_learn": sklearn.__version__, "numpy": np.__version__, "joblib": joblib.__version__, "mlflow": mlflow.__version__}}
    (model_dir / "tfidf_logistic_regression.metadata.json").write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")
    report = {"dataset_revision": REVISION, "train_rows": len(x_train), "validation_rows": len(x_val),
        "selection_metric": "validation macro_f1", "best_name": best_record["name"], "results": results,
        "model_metadata": model_metadata}
    (ROOT / "reports" / "traditional_validation_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected: {best_record['name']}; model saved to {model_path}", flush=True)


if __name__ == "__main__":
    main()
